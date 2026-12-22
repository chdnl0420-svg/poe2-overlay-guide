import cv2
import numpy as np
import pytest

from play_runtime.portal_detail import orange_markers, read_portal_detail


WIDTH = 960
HEIGHT = 576
ORANGE = (0, 110, 235)
MARKER_X = 431.5
MARKER_Y = 352.5
TEXT_WIDTH = 60
TEXT_HEIGHT = 10
TEXT_X = MARKER_X - TEXT_WIDTH / 2
TEXT_Y = MARKER_Y - 12 - TEXT_HEIGHT / 2


@pytest.fixture
def frame():
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    cv2.rectangle(image, (430, 350), (433, 355), ORANGE, -1)
    return image


class FakeWorker:
    def __init__(self, tmp_path, image):
        self.tmp_path = tmp_path
        self.image = image
        self.calls = []
        self.roi = None

    def __call__(self, action, params, timeout=None):
        self.calls.append((action, params, timeout))
        assert action == "screenshot"

        self.roi = params["portalRoi"]
        left, top, width, height, source_width, source_height = self.roi

        assert (source_width, source_height) == (WIDTH, HEIGHT)
        assert 0 <= left < left + width <= WIDTH
        assert 0 <= top < top + height <= HEIGHT

        crop = self.image[top:top + height, left:left + width]
        native = cv2.resize(
            crop,
            (width * 2, height * 2),
            interpolation=cv2.INTER_NEAREST,
        )
        path = self.tmp_path / f"portal_{len(self.calls)}.png"
        assert cv2.imwrite(str(path), native)
        return {"ok": True, "path": str(path)}


class FakeReader:
    def __init__(self, worker):
        self.worker = worker
        self.calls = []

    def recognize_bgr(self, bgr, upscale=3):
        self.calls.append((bgr.shape, upscale))
        left, top, width, height, _, _ = self.worker.roi
        assert bgr.shape == (height * 2, width * 2, 3)

        return [
            {
                "text": "Test Gate",
                "x": round((TEXT_X - left) * 2),
                "y": round((TEXT_Y - top) * 2),
                "w": TEXT_WIDTH * 2,
                "h": TEXT_HEIGHT * 2,
            }
        ]


def test_orange_markers_detects_small_rectangle(frame):
    markers = orange_markers(frame)

    assert len(markers) == 1
    x, y = markers[0]
    assert x == pytest.approx(MARKER_X, abs=2)
    assert y == pytest.approx(MARKER_Y, abs=2)


def test_read_portal_detail_projects_native_coordinates_to_preview(frame, tmp_path):
    worker = FakeWorker(tmp_path, frame)
    reader = FakeReader(worker)

    results = read_portal_detail(frame, reader, worker, index=0)

    assert len(worker.calls) == 1
    assert len(reader.calls) == 1
    assert len(results) == 1

    result = results[0]
    assert result["text"] == "Test Gate"
    assert result["x"] == pytest.approx(TEXT_X, abs=2)
    assert result["y"] == pytest.approx(TEXT_Y, abs=2)
    assert result["w"] == pytest.approx(TEXT_WIDTH, abs=2)
    assert result["h"] == pytest.approx(TEXT_HEIGHT, abs=2)
    assert result["portalX"] == pytest.approx(MARKER_X, abs=2)
    assert result["portalY"] == pytest.approx(MARKER_Y, abs=2)


def test_no_orange_skips_worker_and_reader(tmp_path):
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    worker = FakeWorker(tmp_path, image)
    reader = FakeReader(worker)

    assert orange_markers(image) == []
    assert read_portal_detail(image, reader, worker) == []
    assert worker.calls == []
    assert reader.calls == []


def test_stale_orange_missing_from_native_crop_is_ignored(frame, tmp_path):
    native_preview = np.zeros_like(frame)
    worker = FakeWorker(tmp_path, native_preview)
    reader = FakeReader(worker)

    assert len(orange_markers(frame)) == 1
    assert read_portal_detail(frame, reader, worker) == []
    assert len(worker.calls) == 1


def test_top_left_hud_orange_is_ignored(tmp_path):
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    cv2.rectangle(image, (30, 30), (33, 35), ORANGE, -1)
    worker = FakeWorker(tmp_path, image)
    reader = FakeReader(worker)

    assert orange_markers(image) == []
    assert read_portal_detail(image, reader, worker) == []
    assert worker.calls == []
    assert reader.calls == []


def test_top_left_hud_does_not_displace_valid_marker(frame, tmp_path):
    cv2.rectangle(frame, (30, 30), (33, 35), ORANGE, -1)
    worker = FakeWorker(tmp_path, frame)
    reader = FakeReader(worker)

    markers = orange_markers(frame)
    assert len(markers) == 1
    assert markers[0][0] == pytest.approx(MARKER_X, abs=2)
    assert markers[0][1] == pytest.approx(MARKER_Y, abs=2)

    results = read_portal_detail(frame, reader, worker, index=0)

    assert len(worker.calls) == 1
    assert len(results) == 1
    assert results[0]["text"] == "Test Gate"
    assert results[0]["portalX"] == pytest.approx(MARKER_X, abs=2)
    assert results[0]["portalY"] == pytest.approx(MARKER_Y, abs=2)


def test_verified_portal_points(monkeypatch):
    from play_runtime import portal_detail as pd

    frame = object()
    observations = [(100, 200, 120, 180, "portal")]
    markers = []
    monkeypatch.setattr(pd, "orange_markers", lambda frame: markers)

    assert pd.verified_portal_points(None, observations) == []
    assert pd.verified_portal_points(frame, []) == []

    assert pd.verified_portal_points(frame, observations) == []

    markers[:] = [(100, 200), (104, 200)]
    assert pd.verified_portal_points(frame, observations) == []

    markers[:] = [(102, 200)]
    assert pd.verified_portal_points(frame, observations) == [
        (100, 200, "portal")
    ]

    shared = observations + [(104, 200, 124, 180, "exit")]
    assert pd.verified_portal_points(frame, shared) == []

    markers[:] = [(108, 200)]
    assert pd.verified_portal_points(frame, observations) == [
        (100, 200, "portal")
    ]

    markers[:] = [(109, 200)]
    assert pd.verified_portal_points(frame, observations) == []


def test_damaged_bar():
    from play_runtime.poe2_local_reflex_bot import damaged_bar

    box = {
        "kind": "hp_bar",
        "aimX": 120,
        "aimY": 140,
        "w": 40,
        "barLeft": 100,
        "barTop": 100,
        "barPixels": 25,
    }
    shift = (30, -12)
    hit = {
        "kind": "hp_bar",
        "aimX": 141,
        "aimY": 128,
        "w": 40,
        "barLeft": 130,
        "barTop": 88,
        "barPixels": 7,
    }

    assert damaged_bar(box, [hit], shift) is hit
    assert damaged_bar(box, [], shift) is None

    ambiguous = dict(hit, barLeft=144, barTop=96, barPixels=25)
    assert damaged_bar(box, [hit, ambiguous], shift) is None
    assert damaged_bar(box, [ambiguous, hit], shift) is None

    for key in ("barLeft", "barTop"):
        old_missing = box.copy()
        del old_missing[key]
        assert damaged_bar(old_missing, [hit], shift) is None

        new_missing = hit.copy()
        del new_missing[key]
        assert damaged_bar(box, [new_missing], shift) is None

    assert damaged_bar(box, [dict(hit, barLeft=146)], shift) is None
    assert damaged_bar(box, [dict(hit, barTop=97)], shift) is None
    assert damaged_bar(box, [dict(hit, barLeft=140)], shift) is None
    assert damaged_bar(box, [dict(hit, barTop=94)], shift) is None
    assert damaged_bar(box, [dict(hit, aimX=191)], shift) is None
    assert damaged_bar(box, [dict(hit, barPixels=19)], shift) is None
    assert damaged_bar(box, [dict(hit, barPixels=0)], shift) is None

    boundary = dict(hit, barLeft=139, barTop=93, barPixels=18)
    assert damaged_bar(box, [boundary], shift) is boundary

    unrelated = dict(hit, kind="other")
    assert damaged_bar(box, [unrelated], shift) is None
    assert damaged_bar(box, [unrelated, hit], shift) is hit


def test_strong_approach():
    from play_runtime.poe2_local_reflex_bot import strong_approach

    track = {
        "kind": "motion",
        "misses": 0,
        "largeBody": False,
        "flowMag": 2.0,
    }
    det = {
        "kind": "motion",
        "largeBody": False,
        "flowMag": 2.0,
        "coherence": 0.90,
        "blobArea": 15,
        "flowX": 2.0,
        "flowY": 0.0,
        "aimX": 380.0,
        "aimY": 235.0,
    }

    assert strong_approach(track, det, 5, 0, 960, 500, True)
    assert strong_approach(track, det, 2, 0, 960, 500, True)
    assert strong_approach(track, det, 30, 0, 960, 500, True)
    assert strong_approach(track, det, 60, 0, 1920, 1000, True)
    assert not strong_approach(track, det, 5, 0, 960, 500, False)
    assert not strong_approach(track, dict(det, flowX=-2), 5, 0, 960, 500, True)
    assert not strong_approach(track, dict(det, flowX=0, flowY=2), 5, 0, 960, 500, True)
    assert not strong_approach(track, dict(det, aimX=580), 5, 0, 960, 500, True)
    assert not strong_approach(track, det, 0, 0, 960, 500, True)
    assert not strong_approach(track, det, 1, 0, 960, 500, True)
    assert not strong_approach(track, det, 31, 0, 960, 500, True)
    assert not strong_approach(dict(track, kind="static"), det, 5, 0, 960, 500, True)
    assert not strong_approach(track, dict(det, kind="static"), 5, 0, 960, 500, True)
    assert not strong_approach(dict(track, largeBody=True), det, 5, 0, 960, 500, True)
    assert not strong_approach(track, dict(det, largeBody=True), 5, 0, 960, 500, True)
    assert not strong_approach(dict(track, misses=1), det, 5, 0, 960, 500, True)
    assert not strong_approach(dict(track, flowMag=1.5), det, 5, 0, 960, 500, True)
    assert not strong_approach(track, dict(det, flowMag=1.5), 5, 0, 960, 500, True)
    assert not strong_approach(track, dict(det, coherence=0.79), 5, 0, 960, 500, True)
    assert not strong_approach(track, dict(det, blobArea=9), 5, 0, 960, 500, True)
    assert not strong_approach(track, dict(det, flowX=0), 5, 0, 960, 500, True)
    assert not strong_approach(track, dict(det, aimX=480), 5, 0, 960, 500, True)
    for key in track:
        incomplete = track.copy()
        del incomplete[key]
        assert not strong_approach(incomplete, det, 5, 0, 960, 500, True)
    for key in det.keys() - {"largeBody"}:
        incomplete = det.copy()
        del incomplete[key]
        assert not strong_approach(track, incomplete, 5, 0, 960, 500, True)


def test_blocked_run():
    from play_runtime.tab_atlas import blocked_run

    samples = []
    goal = (750, 1320)
    positions = [(883, 1258), (879, 1255), (881, 1257), (878, 1255)]
    deltas = [(-134, 60), (-83, 116), (-166, 49), (-84, 117)]

    def move(i, now=None, target=goal, remaining=20):
        return blocked_run(
            samples,
            i * 0.55 if now is None else now,
            target,
            positions[i % 4],
            deltas[i % 4],
            remaining,
        )

    assert [move(i) for i in range(4)] == [False, False, False, True]
    assert samples == []

    for i in range(6):
        assert not blocked_run(
            samples, i * 0.55, goal, (883 - i * 5, 1258), deltas[0], 20
        )

    samples.clear()
    for i, remaining in enumerate([30, 27, 24, 22, 21, 20]):
        assert not move(i, remaining=remaining)

    samples.clear()
    for i in range(3):
        assert not move(i)
    assert not move(3, now=3.0)
    assert len(samples) == 1

    samples.clear()
    for i in range(3):
        assert not move(i)
    assert not move(3, target=(751, 1320))
    assert len(samples) == 1

    for target, position, remaining in [
        (None, positions[0], 20),
        (goal, None, 20),
        (goal, positions[0], 0),
        (goal, positions[0], -1),
        (goal, positions[0], None),
    ]:
        samples.clear()
        for i in range(3):
            assert not move(i)
        assert not blocked_run(samples, 1.65, target, position, deltas[0], remaining)
        if target is None or position is None:
            assert samples == []
        else:
            assert [sample[2] for sample in samples] == positions[:3] + [position]
            assert not move(4)

    samples.clear()
    for i in range(4):
        assert not move(i, now=i * 0.3)
    assert move(4, now=1.5)
    assert samples == []

    for i, position in enumerate([(0, 0), (12, 0), (3, 0), (1, 0)]):
        assert not blocked_run(samples, i * 0.55, goal, position, deltas[i], 20)

    samples.clear()
    for i in range(4):
        assert not move(i, now=i * 1.5)
    assert [sample[2] for sample in samples] == positions
    assert sum(samples[-1][0] - sample[0] <= 4.0 for sample in samples) == 3


def test_read_pin_caption():
    import numpy as np
    import cv2
    from play_runtime.portal_detail import read_pin_caption

    class MockReader:
        def __init__(self):
            self.calls = 0

        def recognize_bgr(self, crop, upscale=4):
            self.calls += 1
            assert upscale == 4
            assert crop.ndim == 3 and crop.shape[2] == 3
            assert crop.dtype == np.uint8
            assert np.all(crop[0] == 255)
            assert np.all(crop[-1] == 255)
            assert np.all(crop[:, 0] == 255)
            assert np.all(crop[:, -1] == 255)
            assert np.all((crop == 0) | (crop == 255))

            ink = (crop[:, :, 0] == 0).astype(np.uint8)
            assert cv2.countNonZero(ink) > 0
            x, y, w, h = cv2.boundingRect(ink)
            return [{"text": "TEST", "x": x, "y": y, "w": w, "h": h}]

    reader = MockReader()
    native = np.full((219, 595, 3), (110, 105, 100), dtype=np.uint8)
    h, w = native.shape[:2]
    mx, my = w // 2, round(h * 0.83)

    assert read_pin_caption(native, reader, mx, my) == []
    assert reader.calls == 0

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    caption = "TEST"
    (tw, th), _ = cv2.getTextSize(caption, font, scale, 1)
    origin = (mx - tw // 2, my - round(h * 0.045))

    cv2.putText(native, caption, origin, font, scale, (0, 0, 0), 3, cv2.LINE_8)
    cv2.putText(native, caption, origin, font, scale, (255, 255, 255), 1, cv2.LINE_8)

    expected_mask = (native.min(axis=2) >= 155).astype(np.uint8)
    ex, ey, ew, eh = cv2.boundingRect(expected_mask)

    rows = read_pin_caption(native, reader, mx, my)
    assert reader.calls == 1
    assert rows == [{"text": caption, "x": ex, "y": ey, "w": ew, "h": eh}]

    assert read_pin_caption(None, reader, mx, my) == []
    assert read_pin_caption(native, reader, -1, my) == []
    assert read_pin_caption(native, reader, mx, h) == []
    assert reader.calls == 1
