from unittest.mock import Mock

import cv2
import numpy as np

from play_runtime import poe2_quest_goal_matcher as matcher


def test_native_sign_crop_requires_two_centered_exact_reads(monkeypatch):
    frame = np.full((576, 960, 3), 30, np.uint8)
    frame[201:208, 444:476:2] = 180
    x, y, glyph = matcher.world_sign_boxes(frame, "밀림유적")[0]
    roi = frame[y-26:y+26, x-40:x+40]
    native = cv2.resize(roi, (216, 141), interpolation=cv2.INTER_NEAREST)
    monkeypatch.setattr(cv2, "imread", lambda *_: native)
    worker = Mock(return_value=dict(ok=True, path="mock.png"))
    calls = []

    def read(full="", second="밀림 유적", offset=0):
        def recognize(image, upscale):
            calls.append(upscale)
            h, w = image.shape[:2]
            if image is native:
                text = full
            else:
                assert not image[:12].any() and image.max() == 252
                text = second if upscale == 2.5 else "밀림 유적"
            return [dict(text=text, x=w/2-40+offset, y=h/2-9, w=80, h=18)] if text else []

        return matcher.native_sign_matches(frame, worker, x, y, glyph, recognize, "밀림유적")

    assert read()
    assert calls == [1.5, 2, 1.5, 2.5]
    assert not read(second="밀림 유적지")
    assert not read(offset=20)
    assert not read(full="보관함")


def test_native_sign(monkeypatch):
    frame = np.full((576, 960, 3), 125, np.uint8)
    frame[195:214, 430:490] = 30
    frame[201:208, 444:476:2] = 180
    name = "밀림유적"
    x, y, glyph = matcher.world_sign_boxes(frame, name)[0]
    roi = frame[y-26:y+26, x-40:x+40]
    native = cv2.resize(roi, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    monkeypatch.setattr(cv2, "imread", lambda *_: native)
    worker = Mock(return_value=dict(ok=True, path="mock.png"))
    row = dict(text="밀림 유적", x=72, y=69, w=96, h=21)
    engine = Mock()
    engine.recognize_bgr.return_value = [row]

    def read(target=name):
        return matcher.read_world_signs(frame, target, lambda _: [], worker, engine)

    assert not read("두건쓴자")
    worker.assert_not_called()
    signs = read()
    worker.assert_called_once_with("screenshot", dict(portalRoi=[x-40, y-26, 80, 52, 960, 576]), timeout=1.1)
    assert [c.kwargs["upscale"] for c in engine.recognize_bgr.call_args_list] == [1.5, 2]
    assert matcher.verified_world_signs(frame, signs) == [(x, y, name)]
    moved = np.roll(frame, 2, axis=0)
    moved[209, 444:476:2] = 100
    assert matcher.verified_world_signs(moved, signs)
    assert not matcher.verified_world_signs(np.roll(frame, 5, axis=0), signs)
    row["text"] = "일원 유적"
    assert not read()
    row.update(text="밀림 유적", y=12)
    assert not read()
    row["y"] = 69
    native.fill(35)
    assert not read()
    worker.reset_mock()
    frame[:] = np.roll(frame, 320, axis=1)
    assert not read()
    worker.assert_not_called()
