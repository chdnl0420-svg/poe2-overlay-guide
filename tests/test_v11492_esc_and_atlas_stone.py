import json
from types import SimpleNamespace

import numpy as np

from play_runtime import demo_recording as demo
from play_runtime import vision_session
from play_runtime.vision_atlas_mapping import validate_click_point_safety
from play_runtime.vision_score_run import ScoreRun
from play_runtime.vision_score_scene import Reader, Scene, Target, features, options


class _DummyEncoder:
    def encode(self, _frame):
        return np.zeros(96, np.float32)


def _make_six_button_esc_frame():
    esc_frame = np.zeros((576, 960, 3), dtype=np.uint8)
    for idx in range(6):
        top = 132 + idx * 30
        esc_frame[top:top + 20, 412:548] = 85
        esc_frame[top + 2:top + 18, 414:546] = 28
    return esc_frame


def test_v11492_system_menu_top_left_corner_blocked():
    ok_corner, reason_corner = validate_click_point_safety(40.0 / 960.0, 25.0 / 576.0)
    assert ok_corner is False
    assert reason_corner == "system_menu_zone_blocked"

    ok_safe, _ = validate_click_point_safety(450.0 / 960.0, 220.0 / 576.0)
    assert ok_safe is True

    sc = Scene(
        "hideout",
        (Target("device", (40, 25)), Target("stash", (450, 220))),
        inventory_closed=True,
    )
    opts = options(sc, ())
    pts = [o.point for o in opts if o.point]
    assert (40, 25) not in pts
    assert (450, 220) in pts

    field_sc = Scene("field", (), bars=((40, 12, 50),), inventory_closed=True)
    field_opts = options(field_sc, {"mouse_left": "Freezing_Mark"})
    assert all(not (o.point and o.point[0] <= 80 and o.point[1] <= 45) for o in field_opts)


def test_v11492_pause_menu_without_physical_esc_recovers_with_penalty_and_only_physical_esc_stops(tmp_path, monkeypatch):
    esc_frame = _make_six_button_esc_frame()
    assert demo._esc_pause_menu(esc_frame) is True

    monkeypatch.setattr(demo, "_button_ocr_text", lambda *_a, **_kw: "종료")
    assert demo._pause_menu_info(esc_frame) == (True, None)

    monkeypatch.setattr(demo, "_button_ocr_text", lambda _f, rect, _r=None: "계속하기" if rect[1] < 155 else "설정")
    is_pause, dismiss_pt = demo._pause_menu_info(esc_frame)
    assert is_pause is True
    assert dismiss_pt is not None
    assert 410 <= dismiss_pt[0] <= 550 and 125 <= dismiss_pt[1] <= 170

    reader = Reader()
    monkeypatch.setattr(demo, "physical_esc_triggered", lambda: False)
    paused_scene = reader.read(esc_frame, "hideout", "", None, False, False, private_hub=True)
    assert "pause_dismiss" in paused_scene.signals
    assert "esc_pause" not in paused_scene.signals
    assert paused_scene.targets == (Target("close", dismiss_pt),)

    run = ScoreRun(tmp_path, _DummyEncoder(), "esc-pause-penalty")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    hub = Scene("hideout", (Target("device", (450, 220)),), inventory_closed=True)
    hub_opts = options(hub, ())
    dev_idx = next(i for i, o in enumerate(hub_opts) if o.label == "device")
    monkeypatch.setattr(run.policy, "choose", lambda *a, **kw: dev_idx)
    o1 = run.offer(np.zeros((576, 960, 3), np.uint8), scene=hub, captured=1.0, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(o1, True, 1.02)

    pause_opts = options(paused_scene, ())
    close_idx = next(i for i, o in enumerate(pause_opts) if o.label == "close")
    monkeypatch.setattr(run.policy, "choose", lambda *a, **kw: close_idx)
    o2 = run.offer(esc_frame, scene=paused_scene, captured=2.5, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
    assert run.last_rewards.get("forbidden_action", 0.0) == -2.75
    assert o2 is not None and o2.action.kind == "click" and o2.action.label == "close"
    run.close()

    from test_vision_esc_only import _build_env
    from test_vision_liveness_session import _FakeWin32Probe
    sess_dir = tmp_path / "sess"
    sess_dir.mkdir(parents=True, exist_ok=True)
    h = _build_env(sess_dir, monkeypatch, practice=True)
    monkeypatch.setattr(vision_session, "_default_liveness_probe", lambda: _FakeWin32Probe())
    normal_frame = np.zeros((576, 960, 3), dtype=np.uint8)
    normal_frame[130:430, 320:700] = (90, 120, 150)
    ticks = {"n": 0}
    phys_esc = {"on": False}

    def read_seq(after):
        ticks["n"] += 1
        t = h.clock[0]
        if after is not None and t <= after:
            t = after + 0.25
            h.clock[0] = t + 0.05
        if ticks["n"] <= 3:
            return dict(ok=True, gameHwnd=77, cropFallback=False, captureStart=t, frameId=ticks["n"]), esc_frame
        if ticks["n"] >= 6:
            phys_esc["on"] = True
        return dict(ok=True, gameHwnd=77, cropFallback=False, captureStart=t, frameId=ticks["n"]), normal_frame

    h.state.read_frame_fn = read_seq
    monkeypatch.setattr(vision_session.demo, "_crop", lambda shot, img, rect, *, native=False: (img, None))
    monkeypatch.setattr(vision_session.demo, "physical_esc_triggered", lambda: phys_esc["on"])

    res = vision_session.run(h.root, h.cancel, h.statuses.append, preview=False, practice=True)
    diag = json.loads(h.status_path.read_text(encoding="utf-8"))
    assert diag["reason_code"] == "escape"
    assert "Esc" in res
    assert len(h.dispatched) >= 1
    assert ticks["n"] >= 6


def test_v11492_atlas_selected_slot_empty_stone_penalizes_close_and_wait_and_learns_stone_and_activate(tmp_path, monkeypatch):
    run = ScoreRun(tmp_path, _DummyEncoder(), "atlas-stone-insert")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.supplied = True
    frame = np.zeros((576, 960, 3), np.uint8)
    hub = Scene("hideout", (Target("device", (450, 220)),), inventory_closed=True)
    atlas_empty = Scene(
        "atlas",
        (Target("stone", (720, 380)), Target("close", (600, 16))),
        signals=("atlas", "selected", "slot_empty"),
    )
    atlas_occ = Scene(
        "atlas",
        (Target("activate", (450, 390)), Target("close", (600, 16))),
        signals=("atlas", "selected", "occupied", "inserted", "slot_tier_1"),
    )
    opts_empty = options(atlas_empty, ())
    stone_idx = next(i for i, o in enumerate(opts_empty) if o.label == "stone")
    close_idx = next(i for i, o in enumerate(opts_empty) if o.label == "close")
    wait_idx = next(i for i, o in enumerate(opts_empty) if o.kind == "wait")

    def step(t, scene, idx):
        monkeypatch.setattr(run.policy, "choose", lambda *a, _i=idx, **kw: _i)
        o = run.offer(frame, scene=scene, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
        if o is not None:
            run.ack(o, True, t + 0.02)
        return o

    step(1.0, atlas_empty, close_idx)
    step(2.5, atlas_empty, close_idx)
    assert run.last_rewards.get("setup_lost", 0.0) == 0.0

    step(4.0, hub, 0)
    assert run.last_rewards.get("setup_lost", 0.0) <= -2.25
    assert run.last_rewards.get("interface_waste", 0.0) <= -1.85

    step(5.5, atlas_empty, wait_idx)
    step(7.0, atlas_empty, stone_idx)
    assert run.last_rewards.get("interface_waste", 0.0) <= -0.85

    step(8.5, atlas_occ, 0)
    assert run.last_rewards.get("inserted", 0.0) >= 0.75

    x_e, v_e = features(frame, atlas_empty, opts_empty, np.zeros(96, np.float32), None)
    probs_e = run.policy.probabilities(x_e, v_e)
    assert probs_e[stone_idx] > probs_e[close_idx]
    assert probs_e[stone_idx] > probs_e[wait_idx]

    opts_occ = options(atlas_occ, ())
    act_idx = next(i for i, o in enumerate(opts_occ) if o.label == "activate")
    occ_close_idx = next(i for i, o in enumerate(opts_occ) if o.label == "close")
    occ_wait_idx = next(i for i, o in enumerate(opts_occ) if o.kind == "wait")

    step(10.0, atlas_occ, occ_wait_idx)
    step(11.5, atlas_occ, occ_close_idx)
    assert run.last_rewards.get("interface_waste", 0.0) <= -0.85

    step(13.0, hub, 0)
    assert run.last_rewards.get("setup_lost", 0.0) <= -2.25
    assert run.last_rewards.get("interface_waste", 0.0) <= -1.85

    step(14.5, atlas_occ, act_idx)
    step(16.0, hub, 0)
    x_o, v_o = features(frame, atlas_occ, opts_occ, np.zeros(96, np.float32), None)
    probs_o = run.policy.probabilities(x_o, v_o)
    assert probs_o[act_idx] > probs_o[occ_close_idx]
    assert probs_o[act_idx] > probs_o[occ_wait_idx]
    run.close()
