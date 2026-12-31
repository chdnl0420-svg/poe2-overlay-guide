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

    from play_runtime.vision_score_scene import pure_options
    run = ScoreRun(tmp_path, _DummyEncoder(), "esc-pause-penalty")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    opts = pure_options(())
    click_idx = next(i for i, o in enumerate(opts) if o.kind == "click")
    monkeypatch.setattr(run.policy, "choose", lambda *a, **kw: click_idx)
    o1 = run.offer(np.zeros((576, 960, 3), np.uint8), captured=1.0, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(o1, True, 1.02)

    close_idx = next(i for i, o in enumerate(opts) if o.kind == "click" and o.point != o1.action.point)
    monkeypatch.setattr(run.policy, "choose", lambda *a, **kw: close_idx)
    o2 = run.offer(esc_frame, captured=2.5, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
    assert set(run.last_rewards.keys()) == {"reward_net"}
    assert o2 is not None and o2.action.kind == "click"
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
    from play_runtime.vision_score_scene import encode_visual_state, pure_features, pure_options
    monkeypatch.setattr(ScoreRun, "_bundled_seed_policy_path", lambda self: None)
    run = ScoreRun(tmp_path, _DummyEncoder(), "atlas-stone-insert")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    frame = np.zeros((576, 960, 3), np.uint8)
    opts = pure_options(())
    stone_idx = next(i for i, o in enumerate(opts) if o.kind == "transfer" and abs(o.point[0] - 720) <= 60 and abs(o.point[1] - 380) <= 60)
    act_idx = next(i for i, o in enumerate(opts) if o.kind == "click" and abs(o.point[0] - 450) <= 60 and abs(o.point[1] - 380) <= 60)
    wait_idx = next(i for i, o in enumerate(opts) if o.kind == "wait")

    class _MockNet:
        def __init__(self):
            self.score = 0.0

        def predict(self, before, after, cursor, action_vec, zone_kind):
            return self.score, 0.1, np.zeros(64, dtype=np.float32)

    net = _MockNet()
    run.reward_net = net

    def step(t, idx, score):
        net.score = score
        monkeypatch.setattr(run.policy, "choose", lambda *a, _i=idx, **kw: _i)
        o = run.offer(frame, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
        if o is not None:
            run.ack(o, True, t + 0.02)
        return o

    for k in range(5):
        base = k * 6.0
        step(base + 1.0, wait_idx, 0.0)
        step(base + 2.0, stone_idx, -1.5)
        step(base + 3.0, act_idx, 1.5)
        step(base + 4.0, wait_idx, 1.5)

    st = encode_visual_state(frame, frame, zone_kind="hideout")
    vecs = pure_features(frame, opts, prev_frame=frame)
    probs = run.policy.probabilities(st, vecs)
    assert probs[stone_idx] > probs[wait_idx]
    assert probs[act_idx] > probs[wait_idx]
    run.close()
