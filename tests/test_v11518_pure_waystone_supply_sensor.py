from pathlib import Path
import shutil

import numpy as np


def _make_run(tmp_path, monkeypatch):
    from play_runtime.vision_score_run import ScoreRun

    src = Path(__file__).resolve().parent.parent / "data" / "score_policy_v1.npz"
    assert src.is_file()
    rl_dir = tmp_path / "score_rl"
    rl_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, rl_dir / "score_policy_v1.npz")

    calls = []

    class FakeNet:
        def predict(self, before_frame, after_frame, point, act_vec, zk):
            calls.append((act_vec.copy(), zk))
            return 0.25, 0.05, np.zeros(64, dtype=np.float32)

    run = ScoreRun(tmp_path, None, "v11518-supply-sensor")
    run.reward_net = FakeNet()
    run.book.private_hub = "HideoutShrine:1"
    monkeypatch.setattr("play_runtime.vision_score_run.enqueue_audit_sample", lambda *a, **k: None)
    return run, calls


def _pick_transfer_at(run, point):
    from play_runtime.vision_score_scene import pure_options

    bound = {"move_up": "w", "flask": "1"}
    opts = pure_options(bound, zone_kind="hideout")
    idx = next(i for i, o in enumerate(opts) if o.kind == "transfer" and o.point == point)
    return bound, idx


def test_v11518_atlas_close_to_hideout_sets_need_supply_and_persists_across_reload(tmp_path, monkeypatch):
    from play_runtime.vision_expedition import Expedition
    from play_runtime.vision_score_run import ScoreRun

    run, calls = _make_run(tmp_path, monkeypatch)
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound = {"move_up": "w", "flask": "1"}

    p1 = run.offer(frame, captured=10.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p1.state[381] == 0.0
    assert run.need_waystone_supply() is False
    run.ack(p1, True, 10.1)

    run.observe_log_scene("[SCENE] Set Source [아틀라스]")
    run.observe_log_scene("[SCENE] Set Source [3장]")
    run.observe_log_scene("[SCENE] Set Source [(null)]")
    assert run.need_waystone_supply() is False

    run.observe_log_scene("[SCENE] Set Source [신전 은신처]")
    assert run.need_waystone_supply() is True

    p2 = run.offer(frame, captured=11.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p2.state[381] == 1.0
    assert calls[-1][0][52] == 0.0
    run.ack(p2, True, 11.1)

    p3 = run.offer(frame, captured=12.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p3.state[381] == 1.0
    assert calls[-1][0][52] == 1.0
    assert set(run.last_rewards.keys()) == {"reward_net"}

    exp_reloaded = Expedition(tmp_path / "score_rl")
    assert exp_reloaded.need_supply is True

    run_reloaded = ScoreRun(tmp_path, None, "v11518-reloaded")
    assert run_reloaded.need_waystone_supply() is True
    p_rel = run_reloaded.offer(frame, captured=20.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p_rel.state[381] == 1.0


def test_v11518_transfer_outside_left_stash_grid_does_not_clear_need_supply(tmp_path, monkeypatch):
    import play_runtime.vision_score_run as vsr
    from play_runtime.vision_score_scene import Option, pure_options

    run, calls = _make_run(tmp_path, monkeypatch)
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    run.mark_waystone_supply_needed(True)

    for step_idx, real_pt in enumerate(((60, 62), (20, 62), (660, 226), (60, 514))):
        bound, idx = _pick_transfer_at(run, real_pt)
        monkeypatch.setattr(run.policy, "choose", lambda state, vectors, fixed=idx: fixed)
        prop = run.offer(
            frame,
            captured=10.0 + step_idx,
            zone="HideoutShrine:1",
            kind="hideout",
            atlas=False,
            bound=bound,
        )
        assert prop.action.kind == "transfer" and prop.action.point == real_pt
        assert prop.state[381] == 1.0
        run.ack(prop, True, prop.captured + 0.05)
        assert run.need_waystone_supply() is True
        assert run.book.need_supply is True

    base_t = 30.0
    for idx_pt, bad_pt in enumerate(((80, 62), (20, 62), (660, 220), (60, 514))):
        opts = list(pure_options({"move_up": "w", "flask": "1"}, zone_kind="hideout"))
        opts.append(Option("transfer", point=bad_pt, duration=0.45))
        monkeypatch.setattr(vsr, "pure_options", lambda bound, atlas_bound=False, zone_kind="other", fixed_opts=opts: fixed_opts)
        monkeypatch.setattr(run.policy, "choose", lambda state, vectors, fixed=len(opts) - 1: fixed)
        prop = run.offer(
            frame,
            captured=base_t + idx_pt,
            zone="HideoutShrine:1",
            kind="hideout",
            atlas=False,
            bound={"move_up": "w", "flask": "1"},
        )
        assert prop.action.kind == "transfer" and prop.action.point == bad_pt
        run.ack(prop, True, base_t + idx_pt + 0.05)
        assert run.need_waystone_supply() is True
        assert run.book.need_supply is True


def test_v11518_transfer_inside_left_stash_grid_clears_need_supply_and_sets_supplied(tmp_path, monkeypatch):
    from play_runtime.vision_expedition import Expedition

    run, calls = _make_run(tmp_path, monkeypatch)
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    run.mark_waystone_supply_needed(True)
    assert run.book.supplied is False

    bound, idx = _pick_transfer_at(run, (60, 185))
    monkeypatch.setattr(run.policy, "choose", lambda state, vectors, fixed=idx: fixed)

    p1 = run.offer(frame, captured=10.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p1.state[381] == 1.0
    assert p1.action.kind == "transfer" and p1.action.point == (60, 185)
    run.ack(p1, False, 10.1)
    assert run.need_waystone_supply() is True
    assert run.book.supplied is False

    p2 = run.offer(frame, captured=11.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p2.state[381] == 1.0
    run.ack(p2, True, 11.1)
    assert run.need_waystone_supply() is False
    assert run.book.need_supply is False
    assert run.book.supplied is True
    assert Expedition(tmp_path / "score_rl").need_supply is False
    assert Expedition(tmp_path / "score_rl").supplied is True

    p3 = run.offer(frame, captured=12.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p3.state[381] == 0.0
    assert calls[-1][0][52] == 1.0
    run.ack(p3, True, 12.1)

    p4 = run.offer(frame, captured=13.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p4.state[381] == 0.0
    assert calls[-1][0][52] == 0.0


def test_v11518_hideout_45s_stagnation_combat_return_and_combat_entry_transitions(tmp_path, monkeypatch):
    run, _ = _make_run(tmp_path, monkeypatch)
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound = {"move_up": "w", "flask": "1"}

    p1 = run.offer(frame, captured=100.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p1.state[381] == 0.0
    run.ack(p1, True, 100.1)

    p_before = run.offer(frame, captured=144.9, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p_before.state[381] == 0.0
    assert run.need_waystone_supply() is False
    run.ack(p_before, True, 145.0)

    p_45 = run.offer(frame, captured=145.5, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert run.need_waystone_supply() is True
    assert p_45.state[381] == 1.0
    run.ack(p_45, True, 145.6)

    p_map = run.offer(frame, captured=150.0, zone="MapSteppe:1", kind="combat", atlas=True, bound=bound)
    assert run.need_waystone_supply() is False
    assert p_map.state[381] == 0.0
    run.ack(p_map, True, 150.1)

    run.book.supplied = False
    p_ret = run.offer(frame, captured=160.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert run.need_waystone_supply() is True
    assert p_ret.state[381] == 1.0


def test_v11518_zone_tracker_forwards_live_atlas_abort_scene_to_score_run(tmp_path, monkeypatch):
    import time
    from play_runtime.vision_session import _ZoneTracker

    log_path = tmp_path / "KakaoClient.txt"
    now_str = time.strftime("%Y/%m/%d %H:%M:%S")
    log_path.write_text(
        f"{now_str} 1000 a1 [INFO Client 1234] [SCENE] Set Source [아틀라스]\n"
        f"{now_str} 1001 a1 [INFO Client 1234] [SCENE] Set Source [신전 은신처]\n"
        f'{now_str} 1002 a1 [DEBUG Client 1234] Generating level 65 area "HideoutShrine" with seed 1\n'
        f"{now_str} 1003 a1 [INFO Client 1234] [SCENE] Set Source [성소 은신처]\n",
        encoding="utf-8",
    )
    tracker = _ZoneTracker(log_path=log_path)
    tracker.bind_target(1234, time.time() - 60.0)
    kind, _ = tracker.poll(force=True)
    assert kind == "hideout"
    assert tracker.consume_scene_events() == ()

    run, _ = _make_run(tmp_path, monkeypatch)
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    run.offer(frame, captured=10.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=("move_up",))
    assert run.need_waystone_supply() is False

    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"{now_str} 2000 a1 [INFO Client 1234] [SCENE] Set Source [아틀라스]\n")
        fh.write(f"{now_str} 2001 a1 [INFO Client 1234] [SCENE] Set Source [3장]\n")
        fh.write(f"{now_str} 2002 a1 [INFO Client 1234] [SCENE] Set Source [(null)]\n")
        fh.write(f"{now_str} 2003 a1 [INFO Client 1234] [SCENE] Set Source [신전 은신처]\n")

    kind2, _ = tracker.poll(force=True)
    for ev in tracker.consume_scene_events():
        run.observe_log_scene(ev, zone_kind=kind2)
    assert run.need_waystone_supply() is True
    p_after = run.offer(frame, captured=12.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=("move_up",))
    assert p_after.state[381] == 1.0


def test_v11518_resupplied_stay_suppresses_45s_timeout_and_atlas_combat_entry_resets_pending(tmp_path, monkeypatch):
    run, _ = _make_run(tmp_path, monkeypatch)
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound, idx = _pick_transfer_at(run, (60, 185))

    run.mark_waystone_supply_needed(True)
    monkeypatch.setattr(run.policy, "choose", lambda state, vectors, fixed=idx: fixed)
    p_tx = run.offer(frame, captured=10.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    run.ack(p_tx, True, 10.1)
    assert run.need_waystone_supply() is False

    p_late = run.offer(frame, captured=70.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p_late.state[381] == 0.0
    assert run.need_waystone_supply() is False
    run.ack(p_late, True, 70.1)

    run.observe_log_scene("[SCENE] Set Source [아틀라스]")
    run.observe_log_scene('Generating level 65 area "MapCaldera" with seed 777')
    run.observe_log_scene("[SCENE] Set Source [칼데라]")
    run.observe_log_scene("[SCENE] Set Source [성소 은신처]")
    assert run.need_waystone_supply() is False

    run.observe_log_scene("[SCENE] Set Source [아틀라스]", zone_kind="town")
    run.observe_log_scene("[SCENE] Set Source [지구라트 피난처]", zone_kind="town")
    assert run.need_waystone_supply() is True
    p_town = run.offer(frame, captured=80.0, zone="G_Endgame_Town:1", kind="town", atlas=False, bound=bound)
    assert p_town.state[381] == 1.0
    run.ack(p_town, True, 80.1)
    assert run.need_waystone_supply() is False
    assert run.book.supplied is True

    p_map = run.offer(frame, captured=90.0, zone="MapBoss:1", kind="combat", atlas=True, bound=bound)
    run.ack(p_map, True, 90.1)
    p_dead_ret = run.offer(frame, captured=95.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=1, bound=bound)
    assert run.book.supplied is False
    assert run.need_waystone_supply() is True
    assert p_dead_ret.state[381] == 1.0
