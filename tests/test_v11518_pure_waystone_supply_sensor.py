from pathlib import Path
import shutil

import numpy as np
import pytest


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
    assert p1.state[1437] == 0.0
    assert run.need_waystone_supply() is False
    run.ack(p1, True, 10.1)

    run.observe_log_scene("[SCENE] Set Source [아틀라스]")
    run.observe_log_scene("[SCENE] Set Source [3장]")
    run.observe_log_scene("[SCENE] Set Source [(null)]")
    assert run.need_waystone_supply() is False

    run.observe_log_scene("[SCENE] Set Source [신전 은신처]")
    assert run.need_waystone_supply() is True

    p2 = run.offer(frame, captured=11.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p2.state[1437] == 1.0
    assert calls[-1][0][52] == 0.0
    run.ack(p2, True, 11.1)

    p3 = run.offer(frame, captured=12.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p3.state[1437] == 1.0
    assert calls[-1][0][52] == 1.0
    assert set(run.last_rewards.keys()) == {"reward_net"}

    exp_reloaded = Expedition(tmp_path / "score_rl")
    assert exp_reloaded.need_supply is True

    run_reloaded = ScoreRun(tmp_path, None, "v11518-reloaded")
    assert run_reloaded.need_waystone_supply() is True
    p_rel = run_reloaded.offer(frame, captured=20.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p_rel.state[1437] == 1.0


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
        assert prop.state[1437] == 1.0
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


def test_v11518_closed_stash_preserves_existing_need_through_45s_with_approved_transfers(tmp_path, monkeypatch):
    from play_runtime.vision_expedition import Expedition

    run, calls = _make_run(tmp_path, monkeypatch)
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    run.mark_waystone_supply_needed(True)
    assert run.book.supplied is False

    bound, idx = _pick_transfer_at(run, (60, 185))
    monkeypatch.setattr(run.policy, "choose", lambda state, vectors, fixed=idx: fixed)

    p1 = run.offer(frame, captured=10.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p1.state[1437] == 1.0
    assert p1.action.kind == "transfer" and p1.action.point == (60, 185)
    run.ack(p1, False, 10.1)
    assert run.need_waystone_supply() is True
    assert run.book.supplied is False

    p2 = run.offer(frame, captured=11.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p2.state[1437] == 1.0
    run.ack(p2, True, 11.1)
    assert run.need_waystone_supply() is True
    assert run.book.supplied is False
    assert Expedition(tmp_path / "score_rl").need_supply is True
    assert Expedition(tmp_path / "score_rl").supplied is False

    p3 = run.offer(frame, captured=12.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p3.state[1437] == 1.0
    assert calls[-1][0][52] == 1.0
    run.ack(p3, True, 12.1)

    p4 = run.offer(frame, captured=55.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p4.state[1437] == 1.0
    assert calls[-1][0][52] == 1.0


def test_v11518_hideout_45s_stagnation_combat_return_and_combat_entry_transitions(tmp_path, monkeypatch):
    run, _ = _make_run(tmp_path, monkeypatch)
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound, transfer = _pick_transfer_at(run, (60, 185))
    monkeypatch.setattr(run.policy, "choose", lambda state, vectors: transfer)

    p1 = run.offer(frame, captured=100.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p1.state[1437] == 0.0
    run.ack(p1, True, 100.1)

    p_before = run.offer(frame, captured=144.9, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p_before.state[1437] == 0.0
    assert run.need_waystone_supply() is False
    run.ack(p_before, True, 145.0)

    p_45 = run.offer(frame, captured=145.5, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert run.need_waystone_supply() is True
    assert p_45.state[1437] == 1.0
    run.ack(p_45, True, 145.6)

    p_map = run.offer(frame, captured=150.0, zone="MapSteppe:1", kind="combat", atlas=True, bound=bound)
    assert run.need_waystone_supply() is False
    assert p_map.state[1437] == 0.0
    run.ack(p_map, True, 150.1)

    run.book.supplied = False
    p_ret = run.offer(frame, captured=160.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert run.need_waystone_supply() is True
    assert p_ret.state[1437] == 1.0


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
    assert p_after.state[1437] == 1.0


def test_v11518_resupplied_stay_suppresses_45s_timeout_and_atlas_combat_entry_resets_pending(tmp_path, monkeypatch):
    run, _ = _make_run(tmp_path, monkeypatch)
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound = {"move_up": "w", "flask": "1"}
    before = np.zeros((1080, 1920, 3), dtype=np.uint8)
    after = np.ones_like(before)
    monkeypatch.setattr("play_runtime.vision_waystone_supply.stash_tier_slot",
                        lambda raw, tier: ((40, 92), 2 if raw is before else 1, None))
    monkeypatch.setattr("play_runtime.vision_waystone_supply._bag_stock",
                        lambda reader, *args: (0, 40, ()) if reader.original is before else (1, 39, ()))

    run.mark_waystone_supply_needed(True)
    p_tx = run.offer(frame, captured=10.0, zone="HideoutShrine:1", kind="hideout",
                     native_frame=before, atlas=False, bound=bound)
    run.ack(p_tx, True, 10.1)
    assert run.need_waystone_supply() is True
    run.offer(frame, captured=12.0, zone="HideoutShrine:1", kind="hideout",
              native_frame=after, atlas=False, bound=bound)
    assert run.need_waystone_supply() is False
    from play_runtime.vision_expedition import Expedition
    saved = Expedition(tmp_path / "score_rl")
    assert saved.supplied is True and saved.need_supply is False

    p_late = run.offer(frame, captured=70.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p_late.state[1437] == 0.0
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
    p_town = run.offer(frame, captured=80.0, zone="G_Endgame_Town:1", kind="town",
                       native_frame=before, atlas=False, bound=bound)
    assert p_town.state[1437] == 1.0
    run.ack(p_town, True, 80.1)
    assert run.need_waystone_supply() is True
    run.offer(frame, captured=82.0, zone="G_Endgame_Town:1", kind="town",
              native_frame=after, atlas=False, bound=bound)
    assert run.need_waystone_supply() is False
    assert run.book.supplied is True

    p_map = run.offer(frame, captured=90.0, zone="MapBoss:1", kind="combat", atlas=True, bound=bound)
    run.ack(p_map, True, 90.1)
    p_dead_ret = run.offer(frame, captured=95.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=1, bound=bound)
    assert run.book.supplied is False
    assert run.need_waystone_supply() is True
    assert p_dead_ret.state[1437] == 1.0


def test_stash_receipt_requires_uninterrupted_matching_bag_and_stash_changes(tmp_path, monkeypatch):
    run, _ = _make_run(tmp_path, monkeypatch)
    frame = np.zeros((576, 960, 3), np.uint8)
    native = np.zeros((1080, 1920, 3), np.uint8)
    zone = run.book.private_hub
    counts = [2, 0]
    monkeypatch.setattr("play_runtime.vision_waystone_supply.stash_tier_slot",
                        lambda raw, tier: ((40, 90), counts[0], None))
    monkeypatch.setattr("play_runtime.vision_waystone_supply._bag_stock",
                        lambda *args: (counts[1], 40, ()))
    observe = lambda t, **kw: run._observed_stash_withdrawal(
        kw.get("native", native), frame, None, t, kw.get("zone", zone), "hideout", kw.get("deaths", 0))
    for number, interruption in enumerate((
        lambda t: observe(t, native=None), lambda t: observe(t, zone="Other:1"),
        lambda t: observe(t, deaths=1), lambda t: run.unverified(t, zone, 0),
        lambda t: run.hold_failed(t, zone, "capture_gap"), lambda t: run.interrupt(),
    )):
        start = 20 * number + 1
        counts[:] = 2, 0
        assert not observe(start)
        interruption(start + .2)
        counts[:] = 1, 1
        assert not observe(start + 1)
    counts[:] = 2, 0
    assert not observe(150)
    counts[:] = 1, 1
    assert not observe(170)
    counts[:] = 2, 0
    assert not observe(171)
    counts[:] = 1, 0
    assert not observe(172)
    counts[:] = 2, 0
    assert not observe(173)
    counts[:] = 1, 1
    assert not observe(174)


def test_waystone_tooltip_confirmation_does_not_hold_up_next_policy_decision(tmp_path, monkeypatch):
    import threading

    run, _ = _make_run(tmp_path, monkeypatch)
    frame = np.zeros((576, 960, 3), np.uint8)
    native = np.zeros((1080, 1920, 3), np.uint8)
    cursor = (690, 330)
    stock = [2]
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr("play_runtime.vision_waystone_supply.stash_tier_slot",
                        lambda raw, tier: ((40, 90), stock[0], None))

    def bag(reader, frame, point, tier):
        if stock[0] == 2:
            return 0, 50, ()
        if point is None:
            return None, 49, (cursor,)
        entered.set()
        assert release.wait(1)
        return 1, 49, ()

    monkeypatch.setattr("play_runtime.vision_waystone_supply._bag_stock", bag)
    observe = lambda t: run._observed_stash_withdrawal(native, frame, cursor, t, run.book.private_hub, "hideout", 0)
    assert not observe(1.)
    stock[0] = 1
    try:
        assert not observe(1.2)
        assert entered.wait(1)
    finally:
        release.set()
    assert run._stash_probe[1].result(timeout=1) == 1
    assert observe(1.4)


def test_unknown_bag_between_two_readings_breaks_withdrawal_evidence(tmp_path, monkeypatch):
    run, _ = _make_run(tmp_path, monkeypatch)
    frame = np.zeros((576, 960, 3), np.uint8)
    native = np.zeros((1080, 1920, 3), np.uint8)
    readings = [2, 0, 40, ()]
    monkeypatch.setattr("play_runtime.vision_waystone_supply.stash_tier_slot",
                        lambda raw, tier: ((40, 90), readings[0], None))
    monkeypatch.setattr("play_runtime.vision_waystone_supply._bag_stock",
                        lambda *args: tuple(readings[1:]))
    observe = lambda t: run._observed_stash_withdrawal(native, frame, None, t, run.book.private_hub, "hideout", 0)
    for offset, ambiguous in ((0, ()), (2, ((690, 330),)), (4, ((690, 330), (715, 330)))):
        readings[:] = [2, 0, 40, ()]
        assert not observe(1. + offset)
        readings[:] = [1, None, 39, ambiguous]
        assert not observe(1.2 + offset)
        readings[:] = [1, 1, 39, ()]
        assert not observe(1.4 + offset)


@pytest.mark.parametrize("interruption", ("unreadable", "changed_inventory", "capture_gap"))
def test_pending_tooltip_cannot_cross_an_unreadable_inventory_frame(tmp_path, monkeypatch, interruption):
    import threading

    run, _ = _make_run(tmp_path, monkeypatch)
    frame = np.zeros((576, 960, 3), np.uint8)
    native = np.zeros((1080, 1920, 3), np.uint8)
    point = (690, 330)
    counts = [2, ()]
    release = threading.Event()
    monkeypatch.setattr("play_runtime.vision_waystone_supply.stash_tier_slot",
                        lambda raw, tier: ((40, 90), counts[0], None))

    def bag(reader, frame, cursor, tier):
        if counts[0] == 2:
            return 0, 40, ()
        if cursor:
            assert release.wait(1)
            return 1, 39, ()
        return None, 39, counts[1]

    monkeypatch.setattr("play_runtime.vision_waystone_supply._bag_stock", bag)
    observe = lambda t: run._observed_stash_withdrawal(native, frame, point, t, run.book.private_hub, "hideout", 0)
    assert not observe(1.)
    counts[:] = [1, (point,)]
    assert not observe(1.2)
    future = run._stash_probe[1]
    try:
        if interruption == "unreadable":
            counts[1] = ()
        elif interruption == "changed_inventory":
            native[650:658, 1800:1810] = 128
        else:
            run.unverified(1.25, run.book.private_hub, 0)
        assert not observe(1.3)
    finally:
        release.set()
    assert future.result(timeout=1) == 1
    counts[1] = (point,)
    native[650:658, 1800:1810] = 0
    assert not observe(1.4)
