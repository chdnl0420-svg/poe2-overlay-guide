import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools import legacy_auto_labels as labels


def test_stage(tmp_path):
    play = tmp_path / "play"
    retained = tmp_path / "retained224"
    root = tmp_path / "training"
    paths = [play / "live_capture_cache/live_123_1.jpg", retained / "live_123_2.jpg",
             play / "flight_recorder/clip/000001_raw.jpg",
             play / "flight_recorder/clip/000001_debug.jpg",
             play / "encounters/a_boss.jpg", play / "encounters/b_debug.jpg"]
    for i, path in enumerate(paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(labels.cv2.imencode(".jpg", np.full((8, 8, 3), i * 30, np.uint8))[1].tobytes())
    rows = labels.stage(root, play, retained)
    assert rows == labels.stage(root, play, retained)
    assert len(rows) == 3
    assert {p.read_bytes() for p in (root / "images").glob("*")} == {
        paths[i].read_bytes() for i in (0, 2, 4)}
    assert all(p.exists() for p in paths)
    assert "clip" in {r["group"] for r in rows}


@pytest.mark.parametrize("data", [b"", b"broken jpeg"])
def test_invalid_image(tmp_path, data):
    path = tmp_path / "encounters/a_boss.jpg"
    path.parent.mkdir()
    path.write_bytes(data)
    assert labels.prepare(path) is None
    root = tmp_path / "training"
    assert labels.stage(root, tmp_path, tmp_path / "retained") == []
    assert not list((root / "images").iterdir())


def test_live_scan_limit():
    rows = [dict(source=s, group="g", name=str(i).zfill(4))
            for s in ("flight", "encounter", "live") for i in range(1000)]
    result = list(labels.candidates(rows))
    live = [r["name"] for r in result if r["source"] == "live"]
    assert len(set(live)) == 120
    assert min(live) < "0100" and max(live) > "0900"
    assert len(result) == 2120


def test_privacy():
    bot = SimpleNamespace(is_active_ingame_hud_bgr=lambda f: True,
                          detect_any_ui_panel_open_bgr=lambda f: False)
    frame = np.full((576, 960, 3), 120, np.uint8)
    clean = labels.sanitize(frame, bot, lambda f: False)
    assert clean.any()
    assert not any(x.any() for x in (clean[:26], clean[200:, :450],
                                     clean[:, 731:], clean[480:]))
    assert labels.sanitize(frame, bot, lambda f: True) is None
    assert labels.sanitize(frame[:-1], bot, lambda f: False) is None
    bot.detect_any_ui_panel_open_bgr = lambda f: True
    assert labels.sanitize(frame, bot, lambda f: False) is None
    bot.is_active_ingame_hud_bgr = lambda f: False
    assert labels.sanitize(frame, bot, lambda f: False) is None


def test_failed_attempt_reserved(tmp_path, monkeypatch):
    rows = [{"id": "live-1", "source": "live", "group": "session", "name": "live_1.jpg"}]
    monkeypatch.setattr(labels, "prepare", lambda p: np.zeros((576, 960, 3), np.uint8))
    def fail(image):
        raise RuntimeError()
    with pytest.raises(RuntimeError):
        labels.classify(tmp_path, rows, fail)
    labels.classify(tmp_path, rows, fail)
    assert json.loads((tmp_path / "usage.jsonl").read_text())["id"] == "live-1"
    assert not (tmp_path / "labels.jsonl").exists()
