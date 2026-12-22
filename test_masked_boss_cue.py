import base64
import json
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from play_runtime import boss_death as bd


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(bd, "log_event", Mock())
    rng = np.random.default_rng(13)
    title = rng.integers(0, 2, (11, 352), dtype=np.uint8)
    cue = rng.integers(1, 256, (64, 64), dtype=np.uint8)
    frame = np.full((576, 960, 3), 30, np.uint8)
    frame[256:320, 496:560] = cue[..., None]
    return bd.DeathPatterns(tmp_path), ("boss", 50, title, None), frame, cue


def rule(bar, cue, **extra):
    return dict(zone="z", title=np.packbits(bar[2]).tobytes().hex(),
                kind="slam", escape="away", confidence=.95,
                template=base64.b64encode(cv2.imencode(".png", cue)[1]).decode(), **extra)


@pytest.mark.parametrize("axis", [0, 1])
def test_clipped_cache_cannot_enable_flow_or_block_valid_rule(sample, axis, monkeypatch):
    engine, bar, frame, cue = sample
    clipped = cue.copy()
    np.swapaxes(clipped, 0, axis)[-17:] = 0
    engine.path.write_text(json.dumps({"rules": [rule(bar, clipped)]}))
    engine = bd.DeathPatterns(engine.root)
    engine.observe(frame.copy(), "z", bar, 1)
    engine.observe(frame, "z", bar, 1.1)
    flow = Mock(return_value=(300, 270))
    monkeypatch.setattr(bd, "incoming_slam", flow)
    assert engine.match(frame, "z", bar, (0, 0)) is None
    flow.assert_not_called()
    assert bd.log_event.called
    engine.rows.insert(0, rule(bar, cue))
    assert engine.match(frame, "z", bar)[:2] == (528, 288)
    assert engine.match(frame, "z", ("boss", 50, 1-bar[2], None)) is None
    assert engine.match(np.full_like(frame, 30), "z", bar) is None


def test_one_pixel_overlap_excluded_before_peak_comparison(sample):
    engine, bar, frame, cue = sample
    engine.rows = [rule(bar, cue)]
    frame[120:184, 668:732] = cue[..., None]
    assert engine.match(frame, "z", bar)[:2] == (528, 288)
    frame[256:320, 496:560] = 30
    assert engine.match(frame, "z", bar) is None


def test_save_and_peak_correction_exclude_hud(sample):
    engine, bar, frame, cue = sample
    blank = np.full_like(frame, 30)
    frame[:] = blank
    frame[120:184, 700:764] = cue[..., None]
    frames = [blank, frame, blank]
    result = dict(frame=1, x=636, y=96, kind="slam", escape="away", confidence=.95)
    assert not engine.save("z", bar[2], frames, 1, result)
    assert "hud" in engine.reject_reason
    point = bd.refine_cue(list(map(engine._gray, frames)), 1, 384, 215, "slam")
    if point:
        x, y = point
        assert bd.playfield(np.full_like(frame, 255))[y-32:y+32, x-32:x+32].all()


def test_glow_requires_matching_glow_rule(sample):
    engine, bar, frame, cue = sample
    engine.rows = [rule(bar, cue)]
    glow = (420, 160)
    assert engine.match(frame, "z", bar, glow=glow) is None
    engine.rows.insert(0, rule(bar, cue, trigger="red_glow", response="step"))
    assert engine.match(frame, "z", bar, glow=glow)[:2] == glow
    assert engine.response == "step"
    assert engine.match(frame, "z", ("boss", 50, 1-bar[2], None), glow=glow) is None


def test_flow_requires_current_frame_and_same_observed_title(sample, monkeypatch):
    engine, bar, frame, cue = sample
    engine.rows = [rule(bar, cue)]
    frame.fill(30)
    flow = Mock(return_value=(300, 270))
    monkeypatch.setattr(bd, "incoming_slam", flow)
    other = ("boss", 50, 1-bar[2], None)
    for observed in (other, bar):
        engine.observe(frame.copy(), "z", observed, 1)
        engine.observe(frame, "z", observed, 1.1)
        assert engine.match(frame.copy(), "z", bar, (0, 0)) is None
        hit = engine.match(frame, "z", bar, (0, 0))
        if observed is other:
            assert hit is None
            flow.assert_not_called()
        else:
            assert hit == (300, 270, "slam", "away")
            flow.assert_called_once()


def test_flow_ignores_moving_hud(sample, monkeypatch):
    _, _, frame, cue = sample
    frame.fill(0)
    frame[160:224, 780:844] = cue[..., None]
    current = np.roll(frame, -40, axis=1)
    features = Mock(return_value=None)
    monkeypatch.setattr(cv2, "goodFeaturesToTrack", features)
    assert bd.incoming_slam(frame, current, (0, 0), .1, 38) is None
    assert not features.call_args.args[0].any()
    assert not features.call_args.kwargs["mask"][100, 375]
