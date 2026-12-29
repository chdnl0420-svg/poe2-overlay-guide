import io
import json
import os
from pathlib import Path
import sys
import threading
import time
import zipfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import play_runtime
from play_runtime import github_sync, skill_bar, vision_session
from play_runtime.vision_reward_net import VisionRewardNet
from play_runtime.vision_score_run import ScoreRun
from play_runtime.vision_score_scene import ACTION_DIM, Option, Scene, Target, options


class _DummyEncoder:
    def encode(self, _frame):
        return np.zeros(96, np.float32)


def _dummy_reward_weights(scale: float = 0.01):
    return {
        "c1_w": np.full((16, 10, 3, 3), scale, dtype=np.float32),
        "c1_b": np.zeros((16,), dtype=np.float32),
        "c2_w": np.full((32, 16, 3, 3), scale, dtype=np.float32),
        "c2_b": np.zeros((32,), dtype=np.float32),
        "c3_w": np.full((64, 32, 3, 3), scale, dtype=np.float32),
        "c3_b": np.zeros((64,), dtype=np.float32),
        "fc1_w": np.full((192, 128), scale, dtype=np.float32),
        "fc1_b": np.zeros((128,), dtype=np.float32),
        "head_score_w": np.full((128, 1), scale, dtype=np.float32),
        "head_score_b": np.zeros((1,), dtype=np.float32),
        "head_unc_w": np.full((128, 1), scale, dtype=np.float32),
        "head_unc_b": np.zeros((1,), dtype=np.float32),
    }


def _write_policy_npz(path, *, updates: int, val: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        np.full((193, 64), val, dtype=np.float32),
        np.full((65, 56), val, dtype=np.float32),
        np.full((193, 64), val, dtype=np.float32),
        np.full((65, 56), val, dtype=np.float32),
        updates=updates,
        states=np.zeros((1, 193), dtype=np.float32),
        actions=np.zeros((1, 56), dtype=np.float32),
        rewards=np.zeros((1,), dtype=np.float32),
        following=np.zeros((1, 193), dtype=np.float32),
        sizes=np.array([1], dtype=np.int64),
        choices=np.zeros((1, 56), dtype=np.float32),
    )


def test_v11491_audit_empty_tuple_point_and_hot_reload_reward_net(tmp_path, monkeypatch):
    r_path = tmp_path / "reward_ai" / "reward_net_v1.npz"
    r_path.parent.mkdir(parents=True)
    np.savez(r_path, **_dummy_reward_weights(0.01))

    run = ScoreRun(tmp_path, _DummyEncoder(), "empty-point-hot-reload")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.supplied = True
    frame = np.zeros((576, 960, 3), np.uint8)
    tree = Scene("atlas_tree", (Target("close", (600, 16)),), signals=("atlas_close_ready",))
    hub = Scene("hideout", (Target("device", (450, 220)),), inventory_closed=True)

    run._audit_counter = 24
    opts = options(tree, ())
    close_idx = next(i for i, o in enumerate(opts) if o.label == "close_atlas_tree")
    monkeypatch.setattr(run.policy, "choose", lambda *a, **kw: close_idx)
    offer = run.offer(frame, scene=tree, captured=1.0, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
    assert offer.action.point == ()
    run.ack(offer, True, 1.02)
    run.offer(frame, scene=hub, captured=1.5, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
    samples = list(run._audit_dir.glob("*/sample.json"))
    assert len(samples) == 1
    meta = json.loads(samples[0].read_text(encoding="utf-8"))
    assert meta["action_meta"]["point"] is None

    old_w0 = float(run.reward_net._c1_w[0, 0])
    np.savez(r_path, **_dummy_reward_weights(0.04))
    future_ns = time.time_ns() + 5_000_000_000
    os.utime(r_path, ns=(future_ns, future_ns))
    run._reward_net_last_check = time.monotonic() - 10.0
    run.offer(frame, scene=hub, captured=2.0, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
    new_w0 = float(run.reward_net._c1_w[0, 0])
    assert abs(old_w0 - 0.01) < 1e-5 and abs(new_w0 - 0.04) < 1e-5
    run.close()


def test_v11491_sync_latest_models_preserves_newer_local_policy(tmp_path, monkeypatch):
    root = tmp_path / "training"
    score_dir = root / "score_rl"
    reward_dir = root / "reward_ai"
    local_pol = score_dir / "score_policy_v1.npz"
    _write_policy_npz(local_pol, updates=500, val=0.25)

    bundle_pol = tmp_path / "bundle_pol.npz"
    _write_policy_npz(bundle_pol, updates=120, val=0.05)
    bundle_rew = tmp_path / "bundle_rew.npz"
    np.savez(bundle_rew, **_dummy_reward_weights(0.03))

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.write(bundle_pol, arcname="score_policy_v1.npz")
        zf.write(bundle_rew, arcname="reward_net_v1.npz")
    bundle_bytes = zbuf.getvalue()
    manifest_bytes = json.dumps({
        "version_seq": 7,
        "bundle_file": "models_bundle_latest.zip",
        "reward_net_file": "reward_net_v1.npz",
        "score_policy_file": "score_policy_v1.npz",
    }).encode("utf-8")

    def fake_request_bytes(url, *, method="GET", token="", data=None, accept="", content_type=None, timeout=30.0, extra_headers=None, return_meta=False):
        def ret(st, b):
            return (st, b, {}) if return_meta else (st, b)
        if "/releases/tags/models-latest" in url:
            return ret(200, json.dumps({
                "assets": [
                    {"name": "model_manifest.json", "url": "https://api.github.com/assets/m"},
                    {"name": "models_bundle_latest.zip", "url": "https://api.github.com/assets/b"},
                ]
            }).encode("utf-8"))
        if url.endswith("/assets/m"):
            return ret(200, manifest_bytes)
        if url.endswith("/assets/b"):
            return ret(200, bundle_bytes)
        raise AssertionError(url)

    monkeypatch.setattr(github_sync, "_request_bytes", fake_request_bytes)
    res1 = github_sync.sync_latest_models(root, token="tok", force=True)
    assert res1["updated"] is True and res1["policy_preserved"] is True
    with np.load(local_pol, allow_pickle=False) as d:
        assert int(d["updates"]) == 500 and float(d["arr_0"][0, 0]) == 0.25
    assert (reward_dir / "reward_net_v1.npz").is_file()

    _write_policy_npz(bundle_pol, updates=900, val=0.55)
    zbuf2 = io.BytesIO()
    with zipfile.ZipFile(zbuf2, "w") as zf:
        zf.write(bundle_pol, arcname="score_policy_v1.npz")
        zf.write(bundle_rew, arcname="reward_net_v1.npz")
    bundle_bytes = zbuf2.getvalue()
    manifest_bytes = json.dumps({
        "version_seq": 8,
        "bundle_file": "models_bundle_latest.zip",
        "reward_net_file": "reward_net_v1.npz",
        "score_policy_file": "score_policy_v1.npz",
    }).encode("utf-8")
    res2 = github_sync.sync_latest_models(root, token="tok", force=True)
    assert res2["updated"] is True and res2["policy_preserved"] is False
    with np.load(local_pol, allow_pickle=False) as d:
        assert int(d["updates"]) == 900 and abs(float(d["arr_0"][0, 0]) - 0.55) < 1e-5


def test_v11491_hideout_unsupplied_atlas_waypoint_stash_tab_and_wait_penalties(tmp_path, monkeypatch):
    r_path = tmp_path / "reward_ai" / "reward_net_v1.npz"
    r_path.parent.mkdir(parents=True)
    np.savez(r_path, **_dummy_reward_weights(0.01))

    run = ScoreRun(tmp_path, _DummyEncoder(), "hideout-supply-order")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.supplied = False
    monkeypatch.setattr(run.reward_net, "predict", lambda *a, **kw: (0.8, 0.1, np.zeros(64, np.float32)))
    frame = np.zeros((576, 960, 3), np.uint8)

    hub = Scene("hideout", (Target("stash", (300, 220)), Target("waypoint", (700, 220))), signals=("bag_unmarked", "atlas_checked"), inventory_closed=True)
    hub_wp = Scene("waypoint", (Target("close", (612, 32)),), signals=("waypoint",))
    stash_tabs = Scene(
        "stash",
        (Target("close", (327, 51)), Target("tab", (120, 95))),
        signals=("personal", "bag_unmarked", "supply_empty_t1", "supply_empty_tier"),
    )

    def step(t, scene, label=None, kind=None):
        pool = options(scene, ())
        idx = next(
            i for i, o in enumerate(pool)
            if (label is not None and o.label == label) or (kind is not None and o.kind == kind)
        )
        monkeypatch.setattr(run.policy, "choose", lambda *a, i=idx, **kw: i)
        offer = run.offer(frame, scene=scene, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(offer, True, t + 0.05)

    step(1.0, hub, kind="wait")
    step(2.5, hub, label="open_atlas_tree")
    assert run.last_rewards.get("delay", 0.0) < 0.0 and run.last_rewards.get("reward_net", 0.0) == 0.0
    step(4.0, hub, label="waypoint")
    assert run.last_rewards.get("repeat_view", 0.0) == -2.75
    step(5.5, hub_wp, label="close")
    assert run.last_rewards.get("interface_waste", 0.0) <= -2.25

    step(7.0, stash_tabs, label="close")
    step(8.5, stash_tabs, label="tab")
    assert run.last_rewards.get("interface_waste", 0.0) <= -1.85
    step(10.0, stash_tabs, label="close")
    assert run.last_rewards.get("stash_tab", 0.0) > 0.0
    step(11.5, hub, kind="wait")
    assert run.last_rewards.get("interface_waste", 0.0) == 0.0
    run.close()


def test_v11491_session_recovers_single_frame_exception_and_stops_only_on_cancel_or_esc(tmp_path, monkeypatch):
    root = tmp_path / "training" / "play"
    root.mkdir(parents=True)
    frame = np.zeros((576, 960, 3), np.uint8)
    frame[494:549, 869:922] = (235, 25, 20)
    frame[-20::2, 448:652] = 240
    score_calls = {"n": 0}
    cancel = threading.Event()
    cfg_file = tmp_path / "poe2_production_Config.ini"
    cfg_file.write_text("[ACTION_KEYS]\n", encoding="utf-8")
    hb_file = tmp_path / "overlay_hb.json"
    hb_file.write_text(json.dumps({"running": True, "pid": os.getpid(), "ts": time.time()}), encoding="utf-8")

    from play_runtime import controller as real_ctrl, vision_io_core as real_bot, vision_score_run, vision_waystone_supply
    from play_runtime.vision_liveness import LivenessState

    worker_started = {"on": False}

    class FakeWorkerSession:
        def __init__(self, q):
            self.worker = SimpleNamespace(pid=99, poll=lambda: None)
            self.children = []
            self.cancelled = threading.Event()
            self.stop_event = threading.Event()
            self.exit_reason = None

        def watch_escape(self):
            return None

        def start_worker(self, hwnd, pid):
            worker_started["on"] = True
            return True

        def close_children(self):
            return None

        def stop(self, reason="stop"):
            worker_started["on"] = False
            self.cancelled.set()
            return None

    seq_t = {"t": 100.0, "n": 0}

    def read_frame(timeout=0.3, after=None):
        seq_t["n"] += 1
        if seq_t["n"] > 12:
            cancel.set()
        return (
            {"ok": True, "gameHwnd": 7, "cropFallback": False, "cropX": 0, "cropY": 0, "cropWidth": 960, "cropHeight": 576, "cursorX": 480, "cursorY": 288, "captureStart": time.monotonic(), "frameId": seq_t["n"]},
            frame,
        )

    fake_frames = SimpleNamespace(start=lambda: None, close=lambda: None, read=read_frame)
    fake_score_run = SimpleNamespace(
        reader=SimpleNamespace(
            warmup=lambda *a: None,
            read=lambda *a, **kw: Scene("hideout", ()),
            bind=lambda *a: None,
            log_atlas_open=False,
            log_loading=False,
            log_area_tier=None,
            return_label="",
            captured=0.0,
        ),
        book=SimpleNamespace(unfinished="", private_hub="HideoutShrine:1", cleared=set(), cycles=0),
        recover=lambda *a: None,
        restore_arrival=lambda *a: None,
        restore_insertion=lambda *a: None,
        private_hub=lambda *a: True,
        encode_pool=None,
        has_portal_available=lambda *a: False,
        xp=0.0,
        enemy=0,
        shot=None,
        ack=lambda *a, **kw: None,
        hold_failed=lambda *a: None,
        unverified=lambda *a: None,
        interrupt=lambda *a: None,
        mark_dead_portal_from_log=lambda *a: None,
        pending=None,
        proposal=None,
        _reward_net_before=None,
        snapshot=lambda: {},
        close=lambda: None,
        policy=SimpleNamespace(save=lambda: None, weights=np.zeros(1), encoder=np.zeros(1)),
        raw_frame=frame,
        next_banner=0.0,
        ack_time=0.0,
        atlas_progress=SimpleNamespace(requested=False),
        supply=SimpleNamespace(pending=None, portal_available=False),
        activation=None,
        supply_device_confirmed=lambda: False,
        needs_supply=False,
        verify_insertion=lambda sc, z, t: sc,
        read_parallel=lambda f, t, fn, field=True: (fn(), None),
    )

    def flaky_decision(*_a, **_kw):
        score_calls["n"] += 1
        if score_calls["n"] == 1:
            raise IndexError("simulated tuple index out of range")
        cancel.set()
        return None

    fake_bridge = SimpleNamespace(Predictor=lambda *a: SimpleNamespace(reset=lambda: None, close=lambda: None, encode=lambda *a: [0.0] * 96), model_ready=lambda *a: True, practice_ready=lambda *a: True)
    fake_liveness = SimpleNamespace(
        preflight=lambda *a, **kw: SimpleNamespace(allow_play=True, state=LivenessState.HEALTHY, safe_for_window_calls=True, reason_code="", evidence={}),
        observe=lambda *a, **kw: SimpleNamespace(allow_play=True, state=LivenessState.HEALTHY, safe_for_window_calls=True, reason_code="", evidence={}),
        snapshot=lambda: SimpleNamespace(allow_play=True, safe_for_window_calls=True),
        reset=lambda: None,
        on_focus_change=lambda *a: None,
    )
    fake_tracker = SimpleNamespace(
        bind_target=lambda *a: None,
        instance_key="HideoutShrine:1",
        instance_started_at=0.0,
        last_atlas=None,
        log_atlas_open=False,
        log_loading=False,
        area_tier=None,
        log_zone_name="HideoutShrine",
        zone_name="HideoutShrine",
        log_zone_kind="hideout",
        zone_kind="hideout",
        is_atlas_map=False,
        death_count=0,
        dead_portal_blocks=0,
        poll=lambda force=True: ("hideout", False),
    )

    worker_file = tmp_path / "worker.json"
    status_file = tmp_path / "reflex_bot_status.json"
    stream_status_file = tmp_path / "stream_status.json"
    written = {}

    def fake_write_json(path, data, *a, **kw):
        written[Path(path)] = dict(data)
        return True

    monkeypatch.setattr(real_bot, "WORKER_FILE", worker_file)
    monkeypatch.setattr(real_bot, "STATUS_FILE", status_file)
    monkeypatch.setattr(real_bot, "STREAM_STATUS_FILE", stream_status_file)
    monkeypatch.setattr(real_ctrl, "ROOT", tmp_path)
    monkeypatch.setattr(
        real_ctrl,
        "read",
        lambda path: (
            {"running": True, "pid": os.getpid(), "ts": time.time(), "updatedAt": time.time(), "frameId": 1, "mode": "vision"}
            if Path(path) == hb_file
            else (
                {"pid": 99}
                if (Path(path) == worker_file and worker_started["on"])
                else written.get(Path(path), {})
            )
        ),
    )
    monkeypatch.setattr(real_ctrl, "current_zone_name", "HideoutShrine", raising=False)
    monkeypatch.setattr(real_ctrl, "game_target", lambda: (7, 1))
    monkeypatch.setattr(real_ctrl, "Session", FakeWorkerSession)
    monkeypatch.setattr(real_ctrl, "command", lambda *a, **kw: ["overlay"], raising=False)
    monkeypatch.setattr(real_bot, "OVERLAY_HEARTBEAT_FILE", hb_file)
    monkeypatch.setattr(real_bot, "STOP_FLAG", tmp_path / "stop.flag")
    monkeypatch.setattr(real_bot, "OVERLAY_STOP_FLAG", tmp_path / "ov_stop.flag")
    monkeypatch.setattr(real_bot, "STREAM_STOP_FLAG", tmp_path / "st_stop.flag")
    monkeypatch.setattr(real_bot, "PAUSE_FLAG", tmp_path / "pause.flag")
    monkeypatch.setattr(real_bot, "call_worker", lambda cmd, *a, **kw: (
        ({"ok": True, "pid": 99, "emergencyStopped": False, "userInputSeq": 1, "userMouseTouchSeq": 1}
         if worker_started["on"] else {"ok": False})
        if cmd == "status" else {"ok": True}
    ))
    monkeypatch.setattr(real_bot, "write_json_safe", fake_write_json)
    monkeypatch.setattr(real_bot, "count_tab_overlay_wall_pixels_bgr", lambda *a: 0)
    monkeypatch.setattr(real_bot, "is_active_ingame_hud_bgr", lambda *a: True)
    monkeypatch.setattr(real_bot, "estimate_hp_mp_ratio_bgr", lambda *a: (1.0, 1.0))
    monkeypatch.setattr(skill_bar, "CONFIG", cfg_file)
    monkeypatch.setattr(skill_bar, "catalog", lambda *a: ([], {}))
    monkeypatch.setattr(vision_session, "_bridge", lambda: fake_bridge)
    monkeypatch.setattr(vision_session, "_build_liveness", lambda **kw: fake_liveness)
    monkeypatch.setattr(vision_session, "_build_zone_tracker", lambda **kw: fake_tracker)
    monkeypatch.setattr(vision_session, "_process_create_time", lambda _p: 1.0)
    monkeypatch.setattr(vision_session, "_activate_game", lambda *a: (7, 1, 1.0))
    monkeypatch.setattr(vision_session, "_score_file_snapshot", lambda *a: (("score_policy_v1.npz", 1, 1, "abc"),))
    monkeypatch.setattr(vision_session, "_play_bindings", lambda *a: ({65: "move_left"}, {}))
    monkeypatch.setattr(vision_score_run, "ScoreRun", lambda *a, **kw: fake_score_run)
    monkeypatch.setattr(vision_session, "_score_frame_safety", lambda *a, **kw: "")
    monkeypatch.setattr(vision_session, "_score_decision", flaky_decision)
    monkeypatch.setattr(vision_session, "_attach_hideout_atlas_check", lambda sc, *a: sc)
    monkeypatch.setattr(vision_waystone_supply, "observe_supply_scene", lambda *_a, **_kw: Scene("hideout", ()))
    monkeypatch.setattr(vision_session.demo, "GameFrames", lambda *a, **kw: fake_frames)
    monkeypatch.setattr(vision_session.demo, "_client", lambda *a: (0, 0, 960, 576))
    monkeypatch.setattr(vision_session.demo, "_target", lambda t: t)
    monkeypatch.setattr(vision_session.demo, "_foreground_game", lambda: (7, 1, 1.0))
    monkeypatch.setattr(vision_session.demo, "_guard", lambda *a, **kw: None)
    monkeypatch.setattr(vision_session.demo, "_down", lambda *a: False)
    monkeypatch.setattr(vision_session.demo, "physical_esc_triggered", lambda: False)
    monkeypatch.setattr(vision_session.demo, "_esc_pause_menu", lambda *a: False)
    monkeypatch.setattr(vision_session.demo, "_crop", lambda *a, **kw: (frame, [0.5, 0.5]))
    monkeypatch.setattr(vision_session.demo, "client_view", lambda *a: frame)
    monkeypatch.setattr(vision_session.demo, "_load_bindings", lambda *a: {})

    vision_session.run(root, cancel, lambda _m: None, preview=False, practice=True)
    assert score_calls["n"] >= 2
    assert (root / "session_exception.log").is_file()


def test_v11491_stash_hides_dropdown_tab_when_map_tab_already_open(tmp_path, monkeypatch):
    from play_runtime import vision_waystone_supply as mod

    f = np.full((576, 960, 3), 42, np.uint8)
    f[402:404, 7:306] = 95
    reader = SimpleNamespace(frame=f, original=f)
    supply = mod.WaystoneSupply(tmp_path)
    close = Target("close", (294, 35))
    dropdown_tab = Target("tab", (342, 68))
    stash = Scene("stash", (close, dropdown_tab), signals=("personal", "bag_unmarked"))

    monkeypatch.setattr(mod, "stash_tier_slot", lambda *a: ((41, 97), 0, None))
    monkeypatch.setattr(mod, "_bag_stock", lambda *a: (0, 41, ()))
    empty_res = mod.observe_supply_scene(supply, reader, f, stash, None, "", True, "HideoutShrine:1", 1.0)
    assert empty_res is not None
    assert dropdown_tab not in empty_res.targets
    assert empty_res.targets == (close,)

    monkeypatch.setattr(mod, "stash_tier_slot", lambda *a: ((41, 97), 3, False))
    stock_res = mod.observe_supply_scene(supply, reader, f, stash, None, "", True, "HideoutShrine:1", 2.0)
    assert stock_res is not None
    assert dropdown_tab not in stock_res.targets
    assert Target("tab", (41, 97)) in stock_res.targets


def test_v11491_stash_tab_repeat_click_never_farms_bonus(tmp_path, monkeypatch):
    run = ScoreRun(tmp_path, _DummyEncoder(), "stash-tab-no-farm")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.supplied = False
    frame = np.zeros((576, 960, 3), np.uint8)
    stash_with_stock = Scene(
        "stash",
        (Target("tab", (41, 97)), Target("close", (294, 35))),
        signals=("personal", "supply_stock_available", "supply_select_tier"),
    )
    opts = options(stash_with_stock, ())
    tab_idx = next(i for i, o in enumerate(opts) if o.label == "tab")
    monkeypatch.setattr(run.policy, "choose", lambda *a, **kw: tab_idx)

    o1 = run.offer(frame, scene=stash_with_stock, captured=1.0, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(o1, True, 1.02)
    o2 = run.offer(frame, scene=stash_with_stock, captured=2.5, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
    assert run.last_rewards.get("stash_tab", 0.0) == 0.35
    run.ack(o2, True, 2.52)
    run.offer(frame, scene=stash_with_stock, captured=4.0, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
    assert "stash_tab" not in run.last_rewards
    assert run.last_rewards.get("delay", 0.0) < 0.0
    run.close()


def test_v11491_preserve_policy_defers_remote_policy_until_next_session(tmp_path, monkeypatch):
    root = tmp_path / "training"
    score_dir = root / "score_rl"
    reward_dir = root / "reward_ai"
    local_pol = score_dir / "score_policy_v1.npz"
    _write_policy_npz(local_pol, updates=100, val=0.25)

    bundle_pol = tmp_path / "bundle_pol.npz"
    _write_policy_npz(bundle_pol, updates=500, val=0.75)
    bundle_rew = tmp_path / "bundle_rew.npz"
    np.savez(bundle_rew, **_dummy_reward_weights(0.06))

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.write(bundle_pol, arcname="score_policy_v1.npz")
        zf.write(bundle_rew, arcname="reward_net_v1.npz")
    bundle_bytes = zbuf.getvalue()
    manifest_bytes = json.dumps({
        "version_seq": 9,
        "bundle_file": "models_bundle_latest.zip",
        "reward_net_file": "reward_net_v1.npz",
        "score_policy_file": "score_policy_v1.npz",
    }).encode("utf-8")

    monkeypatch.setattr(github_sync, "resolve_sync_token", lambda *_a, **_kw: ("tok", "env"))
    monkeypatch.setattr(
        github_sync,
        "_guarded_request",
        lambda *_a, **_kw: (
            200,
            json.dumps({
                "assets": [
                    {"name": "model_manifest.json", "url": "https://api.example/manifest"},
                    {"name": "models_bundle_latest.zip", "url": "https://api.example/bundle"},
                ]
            }).encode("utf-8"),
            {"ETag": '"etag-9"'},
        ),
    )
    monkeypatch.setattr(
        github_sync,
        "_download_release_asset",
        lambda asset, *_a, **_kw: manifest_bytes if asset["name"] == "model_manifest.json" else bundle_bytes,
    )

    res1 = github_sync.sync_latest_models(root, force=True, preserve_policy=True)
    assert res1["updated"] is True
    assert res1["policy_preserved"] is True
    assert res1["policy_deferred"] is True
    with np.load(local_pol, allow_pickle=False) as d:
        assert int(d["updates"]) == 100
    assert (reward_dir / "reward_net_v1.npz").is_file()

    res2 = github_sync.sync_latest_models(root, force=True, preserve_policy=False)
    assert res2["updated"] is True
    assert res2["policy_preserved"] is False
    assert res2["policy_deferred"] is False
    with np.load(local_pol, allow_pickle=False) as d:
        assert int(d["updates"]) == 500
        assert float(d["arr_0"][0, 0]) == 0.75


def test_v11491_score_policy_self_save_and_reward_reload_survive_recovery_snapshot(tmp_path, monkeypatch):
    root = tmp_path / "training" / "play"
    score_dir = root / "score_rl"
    reward_dir = root / "reward_ai"
    score_dir.mkdir(parents=True)
    reward_dir.mkdir(parents=True)
    _write_policy_npz(score_dir / "score_policy_v1.npz", updates=10, val=0.1)
    np.savez(reward_dir / "reward_net_v1.npz", **_dummy_reward_weights(0.01))

    frame = np.zeros((576, 960, 3), np.uint8)
    frame[494:549, 869:922] = (235, 25, 20)
    frame[-20::2, 448:652] = 240
    cancel = threading.Event()
    cfg_file = tmp_path / "poe2_production_Config.ini"
    cfg_file.write_text("[ACTION_KEYS]\n", encoding="utf-8")
    hb_file = tmp_path / "overlay_hb.json"
    hb_file.write_text(json.dumps({"running": True, "pid": os.getpid(), "ts": time.time()}), encoding="utf-8")

    from play_runtime import controller as real_ctrl, vision_io_core as real_bot, vision_score_run, vision_waystone_supply
    from play_runtime.vision_liveness import LivenessState
    from play_runtime.vision_score_policy import ScorePolicy

    real_policy = ScorePolicy(score_dir, 193, ACTION_DIM)
    calls = {"n": 0}
    worker_started = {"on": False}

    class FakeWorkerSession:
        def __init__(self, q):
            self.worker = SimpleNamespace(pid=99, poll=lambda: None)
            self.children = []
            self.cancelled = threading.Event()
            self.stop_event = threading.Event()
            self.exit_reason = None

        def watch_escape(self):
            return None

        def start_worker(self, hwnd, pid):
            worker_started["on"] = True
            return True

        def close_children(self):
            return None

        def stop(self, reason="stop"):
            worker_started["on"] = False
            self.cancelled.set()
            return None

    seq = {"n": 0}

    def read_frame(timeout=0.3, after=None):
        seq["n"] += 1
        if seq["n"] > 12:
            cancel.set()
        return (
            {"ok": True, "gameHwnd": 7, "cropFallback": False, "cropX": 0, "cropY": 0, "cropWidth": 960, "cropHeight": 576, "cursorX": 480, "cursorY": 288, "captureStart": time.monotonic(), "frameId": seq["n"]},
            frame,
        )

    fake_score_run = SimpleNamespace(
        reader=SimpleNamespace(warmup=lambda *a: None, read=lambda *a, **kw: Scene("hideout", ()), bind=lambda *a: None, log_atlas_open=False, log_loading=False, log_area_tier=None, return_label="", captured=0.0),
        book=SimpleNamespace(unfinished="", private_hub="HideoutShrine:1", cleared=set(), cycles=0),
        recover=lambda *a: None,
        restore_arrival=lambda *a: None,
        restore_insertion=lambda *a: None,
        private_hub=lambda *a: True,
        encode_pool=None,
        has_portal_available=lambda *a: False,
        xp=0.0,
        enemy=0,
        shot=None,
        ack=lambda *a, **kw: None,
        hold_failed=lambda *a: None,
        unverified=lambda *a: None,
        interrupt=lambda *a: None,
        mark_dead_portal_from_log=lambda *a: None,
        pending=None,
        proposal=None,
        snapshot=lambda: {},
        close=lambda: None,
        policy=real_policy,
        raw_frame=frame,
        next_banner=0.0,
        ack_time=0.0,
        atlas_progress=SimpleNamespace(requested=False),
        supply=SimpleNamespace(pending=None, portal_available=False),
        activation=None,
        supply_device_confirmed=lambda: False,
        needs_supply=False,
        verify_insertion=lambda sc, z, t: sc,
        read_parallel=lambda f, t, fn, field=True: (fn(), None),
    )

    def mutate_then_recover(*_a, **_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            real_policy.replay.append((np.zeros(193, np.float32), np.zeros(ACTION_DIM, np.float32), 0.1, np.zeros(193, np.float32), [np.zeros((1, ACTION_DIM), np.float32)]))
            real_policy.save()
            np.savez(reward_dir / "reward_net_v1.npz", **_dummy_reward_weights(0.05))
            raise RuntimeError("transient error after self-save and reward hot-reload")
        cancel.set()
        return None

    fake_bridge = SimpleNamespace(Predictor=lambda *a: SimpleNamespace(reset=lambda: None, close=lambda: None, encode=lambda *a: [0.0] * 96), model_ready=lambda *a: True, practice_ready=lambda *a: True)
    fake_liveness = SimpleNamespace(
        preflight=lambda *a, **kw: SimpleNamespace(allow_play=True, state=LivenessState.HEALTHY, safe_for_window_calls=True, reason_code="", evidence={}),
        observe=lambda *a, **kw: SimpleNamespace(allow_play=True, state=LivenessState.HEALTHY, safe_for_window_calls=True, reason_code="", evidence={}),
        snapshot=lambda: SimpleNamespace(allow_play=True, safe_for_window_calls=True),
        reset=lambda: None,
        on_focus_change=lambda *a: None,
    )
    fake_tracker = SimpleNamespace(
        bind_target=lambda *a: None,
        instance_key="HideoutShrine:1",
        instance_started_at=0.0,
        last_atlas=None,
        log_atlas_open=False,
        log_loading=False,
        area_tier=None,
        log_zone_name="HideoutShrine",
        zone_name="HideoutShrine",
        log_zone_kind="hideout",
        zone_kind="hideout",
        is_atlas_map=False,
        death_count=0,
        dead_portal_blocks=0,
        poll=lambda force=True: ("hideout", False),
    )

    worker_file = tmp_path / "worker.json"
    status_file = tmp_path / "reflex_bot_status.json"
    stream_status_file = tmp_path / "stream_status.json"
    written = {}
    monkeypatch.setattr(real_bot, "WORKER_FILE", worker_file)
    monkeypatch.setattr(real_bot, "STATUS_FILE", status_file)
    monkeypatch.setattr(real_bot, "STREAM_STATUS_FILE", stream_status_file)
    monkeypatch.setattr(real_ctrl, "ROOT", tmp_path)
    monkeypatch.setattr(
        real_ctrl,
        "read",
        lambda path: (
            {"running": True, "pid": os.getpid(), "ts": time.time(), "updatedAt": time.time(), "frameId": 1, "mode": "vision"}
            if Path(path) == hb_file
            else ({"pid": 99} if (Path(path) == worker_file and worker_started["on"]) else written.get(Path(path), {}))
        ),
    )
    monkeypatch.setattr(real_ctrl, "current_zone_name", "HideoutShrine", raising=False)
    monkeypatch.setattr(real_ctrl, "game_target", lambda: (7, 1))
    monkeypatch.setattr(real_ctrl, "Session", FakeWorkerSession)
    monkeypatch.setattr(real_ctrl, "command", lambda *a, **kw: ["overlay"], raising=False)
    monkeypatch.setattr(real_bot, "OVERLAY_HEARTBEAT_FILE", hb_file)
    monkeypatch.setattr(real_bot, "STOP_FLAG", tmp_path / "stop.flag")
    monkeypatch.setattr(real_bot, "OVERLAY_STOP_FLAG", tmp_path / "ov_stop.flag")
    monkeypatch.setattr(real_bot, "STREAM_STOP_FLAG", tmp_path / "st_stop.flag")
    monkeypatch.setattr(real_bot, "PAUSE_FLAG", tmp_path / "pause.flag")
    monkeypatch.setattr(real_bot, "call_worker", lambda cmd, *a, **kw: (({"ok": True, "pid": 99, "emergencyStopped": False, "userInputSeq": 1, "userMouseTouchSeq": 1} if worker_started["on"] else {"ok": False}) if cmd == "status" else {"ok": True}))
    monkeypatch.setattr(real_bot, "write_json_safe", lambda path, data, *a, **kw: (written.__setitem__(Path(path), dict(data)), True)[1])
    monkeypatch.setattr(real_bot, "count_tab_overlay_wall_pixels_bgr", lambda *a: 0)
    monkeypatch.setattr(real_bot, "is_active_ingame_hud_bgr", lambda *a: True)
    monkeypatch.setattr(real_bot, "estimate_hp_mp_ratio_bgr", lambda *a: (1.0, 1.0))
    monkeypatch.setattr(skill_bar, "CONFIG", cfg_file)
    monkeypatch.setattr(skill_bar, "catalog", lambda *a: ([], {}))
    monkeypatch.setattr(vision_session, "_bridge", lambda: fake_bridge)
    monkeypatch.setattr(vision_session, "_build_liveness", lambda **kw: fake_liveness)
    monkeypatch.setattr(vision_session, "_build_zone_tracker", lambda **kw: fake_tracker)
    monkeypatch.setattr(vision_session, "_process_create_time", lambda _p: 1.0)
    monkeypatch.setattr(vision_session, "_activate_game", lambda *a: (7, 1, 1.0))
    monkeypatch.setattr(vision_session, "_play_bindings", lambda *a: ({65: "move_left"}, {}))
    monkeypatch.setattr(vision_score_run, "ScoreRun", lambda *a, **kw: fake_score_run)
    monkeypatch.setattr(vision_session, "_score_frame_safety", lambda *a, **kw: "")
    monkeypatch.setattr(vision_session, "_score_decision", mutate_then_recover)
    monkeypatch.setattr(vision_session, "_attach_hideout_atlas_check", lambda sc, *a: sc)
    monkeypatch.setattr(vision_waystone_supply, "observe_supply_scene", lambda *_a, **_kw: Scene("hideout", ()))
    monkeypatch.setattr(vision_session.demo, "GameFrames", lambda *a, **kw: SimpleNamespace(start=lambda: None, close=lambda: None, read=read_frame))
    monkeypatch.setattr(vision_session.demo, "_client", lambda *a: (0, 0, 960, 576))
    monkeypatch.setattr(vision_session.demo, "_target", lambda t: t)
    monkeypatch.setattr(vision_session.demo, "_foreground_game", lambda: (7, 1, 1.0))
    monkeypatch.setattr(vision_session.demo, "_guard", lambda *a, **kw: None)
    monkeypatch.setattr(vision_session.demo, "_down", lambda *a: False)
    monkeypatch.setattr(vision_session.demo, "physical_esc_triggered", lambda: False)
    monkeypatch.setattr(vision_session.demo, "_esc_pause_menu", lambda *a: False)
    monkeypatch.setattr(vision_session.demo, "_crop", lambda *a, **kw: (frame, [0.5, 0.5]))
    monkeypatch.setattr(vision_session.demo, "client_view", lambda *a: frame)
    monkeypatch.setattr(vision_session.demo, "_load_bindings", lambda *a: {})

    result = vision_session.run(root, cancel, lambda _m: None, preview=False, practice=True)
    assert "모델" not in result
    assert calls["n"] >= 2
