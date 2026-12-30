from types import SimpleNamespace
import numpy as np
import pytest

from play_runtime import vision_actions, vision_score_run, vision_score_scene, vision_session, vision_waystone_supply


def test_reader_read_ignores_legacy_hud_and_menu_detail_strings_but_blocks_pause_and_chat(monkeypatch):
    reader = vision_score_scene.Reader()
    frame = np.zeros((576, 960, 3), np.uint8)
    reader.bind(frame, frame, 1.0)
    monkeypatch.setattr(vision_score_scene, "frontier_offsets", lambda *a: ())
    monkeypatch.setattr(vision_score_scene, "overhead_bars", lambda *a: ())
    monkeypatch.setattr(vision_score_scene, "portal_button", lambda *a: None)
    monkeypatch.setattr(vision_score_scene, "rings", lambda *a: [])
    monkeypatch.setattr(vision_score_scene, "_waypoint", lambda *a: None)
    monkeypatch.setattr(vision_score_scene, "landmark_offset", lambda *a: None)
    monkeypatch.setattr(vision_score_scene.vision_io_core, "flat_drop_plates", lambda *a: ())
    monkeypatch.setattr(vision_score_scene.vision_io_core, "estimate_hp_mp_ratio_bgr", lambda *a: (0.9, 0.9))

    for detail in ("", "HUD 미감지", "생명력 확인 실패", "메뉴 또는 패널"):
        sc_field = reader.read(frame, "field", detail, None, False, False)
        assert sc_field is not None and sc_field.screen == "field"
        sc_hub = reader.read(frame, "hideout", detail, None, False, False, private_hub=True)
        assert sc_hub is not None and sc_hub.screen == "hideout"

    assert reader.read(frame, "field", "일시정지 메뉴 또는 대화창", None, False, False) is not None
    chat_field = reader.read(frame, "field", "채팅 입력창", None, False, False)
    assert chat_field is not None and "chat_open" in chat_field.signals
    chat_opts = vision_score_scene.options(chat_field, {"move_up": "move_up"})
    assert all(o.kind not in ("play", "panel") for o in chat_opts)
    assert any(o.kind == "click" and o.label == "close" and o.point == (480, 120) for o in chat_opts)
    assert reader.read(frame, "hideout", "일시정지 메뉴 또는 대화창", None, False, False, private_hub=True) is not None


def test_score_ui_skips_double_view_ocr_for_normal_clicks_and_keeps_spend_recheck(monkeypatch):
    calls = []
    sent = []

    def fail_view():
        calls.append("view")
        return vision_score_scene.Scene("stash")

    for kind, label, pt in (
        ("click", "close", (294, 35)),
        ("click", "node", (420, 220)),
        ("click", "activate", (414, 381)),
        ("transfer", "stone", (668, 357)),
    ):
        sent.clear()
        calls.clear()
        offer = SimpleNamespace(screen="atlas", action=vision_score_scene.Option(kind, point=pt, label=label))
        assert vision_session._score_ui(
            offer,
            {"client": (0, 0, 960, 576)},
            fail_view,
            lambda cmd, params: sent.append((cmd, params)) or {"ok": True},
        )
        assert calls == []
        assert [c[0] for c in sent] == ["mouse_curve", "click"]

    spend_calls = []
    spend_offer = SimpleNamespace(screen="vendor", action=vision_score_scene.Option("transfer", point=(188, 161), label="buy_t1"))
    assert not vision_session._score_ui(
        spend_offer,
        {"client": (0, 0, 960, 576)},
        lambda: spend_calls.append("view") or vision_score_scene.Scene("vendor"),
        lambda *a: {"ok": True},
    )
    assert len(spend_calls) >= 1

    passive_offer = SimpleNamespace(screen="atlas_tree", action=vision_score_scene.Option("click", point=(480, 200), label="atlas_allocate"))
    assert not vision_session._score_ui(
        passive_offer,
        {"client": (0, 0, 960, 576)},
        lambda: vision_score_scene.Scene("atlas_tree"),
        lambda *a: {"ok": True},
    )


def test_ack_accepts_delayed_dispatch_without_late_ack_drop(tmp_path):
    enc = SimpleNamespace(encode=lambda f: np.zeros(96, np.float32))
    run = vision_score_run.ScoreRun(tmp_path, enc, "late_ack_test")
    try:
        frame = np.zeros((576, 960, 3), np.uint8)
        scene = vision_score_scene.Scene("hideout", (vision_score_scene.Target("device", (460, 220)),), inventory_closed=True)
        offer = run.offer(frame, scene=scene, captured=10.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(offer, True, 11.5)
        assert run.approved == 1
        assert run.rejected == 0
    finally:
        run.close()


def test_combat_options_and_clear_aim_remove_terrain_blocking_while_preserving_equipped_zone(monkeypatch):
    frame = np.zeros((576, 960, 3), np.uint8)
    full_mask = np.full((576, 960), 255, dtype=np.uint8)
    zones = SimpleNamespace(forbidden=full_mask, waypoint_mask=full_mask, attack_mask=full_mask)
    monkeypatch.setattr(vision_score_scene.vision_io_core, "ground_label_at", lambda *a: True)
    monkeypatch.setattr(vision_score_scene.vision_io_core, "waypoint_destination", lambda *a: True)
    scene = vision_score_scene.Scene("field", bars=((680, 220, 40),), zones=zones, frame=frame)
    choices = vision_score_scene.options(scene, {"move_up": "move_up", "dodge": "dodge", "skill_6": "Snipe"})
    assert any(c.kind == "play" and "dodge" in c.keys for c in choices)
    assert any(c.kind == "play" and "skill_6" in c.keys for c in choices)

    bot = SimpleNamespace(
        build_interaction_zones_bgr=lambda *a: zones,
        ground_label_at=lambda *a: True,
        waypoint_destination=lambda *a: True,
    )
    vision_session._clear_aim(bot, frame, (750, 200))

    inv_frame = frame.copy()
    inv_frame[40:56, 740:860:2] = (30, 175, 225)
    inv_frame[40:56, 741:860:2] = (20, 95, 130)
    inv_frame[42:54, 935:948:2] = (30, 150, 210)
    with pytest.raises(vision_session._Stop) as err:
        vision_session._clear_aim(bot, inv_frame, (750, 200))
    assert err.value.code == "equipped_danger_zone_blocked"

    shot = {"client": (0, 0, 960, 576)}
    pt, reason, _ = vision_actions._resolve_point({"keys": ["mouse_right"], "cursor": [0.80, 0.45], "confidence": 0.9}, shot, frame)
    assert pt == {"x": 768, "y": 259} and reason == ""
    pt_inv, reason_inv, _ = vision_actions._resolve_point({"keys": ["mouse_right"], "cursor": [0.80, 0.45], "confidence": 0.9}, shot, inv_frame)
    assert pt_inv is None and reason_inv


def test_verify_insertion_and_observe_supply_scene_expose_all_visible_targets(tmp_path, monkeypatch):
    enc = SimpleNamespace(encode=lambda f: np.zeros(96, np.float32))
    run = vision_score_run.ScoreRun(tmp_path, enc, "unmasked_targets")
    try:
        zone = "HideoutShrine:1"
        run.book.private_hub = zone
        run.book.stages.add("activated")
        atlas = vision_score_scene.Scene(
            "atlas",
            (
                vision_score_scene.Target("stone", (668, 357)),
                vision_score_scene.Target("activate", (414, 381)),
                vision_score_scene.Target("close", (600, 18)),
            ),
            signals=("atlas", "selected", "occupied", "slot_tier_one", "tier_incompatible"),
        )
        out = run.verify_insertion(atlas, zone, 10.0)
        assert {t.name for t in out.targets} == {"stone", "activate", "close"}
    finally:
        run.close()

    frame = np.zeros((576, 960, 3), np.uint8)
    reader = SimpleNamespace(frame=frame, original=frame)
    supply = vision_waystone_supply.WaystoneSupply(tmp_path)
    monkeypatch.setattr(vision_score_scene, "stash_border_only", lambda *a: True)
    monkeypatch.setattr(vision_waystone_supply, "stash_tier_slot", lambda *a: ((41, 97), 1, True))
    monkeypatch.setattr(vision_waystone_supply, "_bag_stock", lambda *a: (1, 40, ()))
    stash = vision_score_scene.Scene(
        "stash",
        (vision_score_scene.Target("close", (294, 35)), vision_score_scene.Target("stone", (40, 220))),
        signals=("personal", "bag_marked"),
    )
    obs = vision_waystone_supply.observe_supply_scene(supply, reader, frame, stash, (294, 35), "", True, zone, 5.0)
    assert {t.name for t in obs.targets} == {"close", "stone"}


def test_field_removed_right_side_and_non_inventory_gates(monkeypatch):
    frame = np.zeros((576, 960, 3), np.uint8)
    scene_field = vision_score_scene.Scene("field", bars=((700, 200, 40),), inventory_closed=True)
    choices_field = vision_score_scene.options(
        scene_field, {"mouse_left": "Freezing_Mark", "mouse_right": "Ice_Shot", "skill_6": "Snipe"}
    )
    assert any(c.keys == ("mouse_left",) and c.point == (700, 224) for c in choices_field)
    assert any(c.keys == ("mouse_right",) and c.point == (700, 224) for c in choices_field)
    assert any(c.keys == ("skill_6",) and c.point == (700, 224) for c in choices_field)

    closed_right = vision_score_scene.Scene(
        "hideout", (vision_score_scene.Target("device", (740, 220)),), inventory_closed=True
    )
    assert any(c.label == "device" and c.point == (740, 220) for c in vision_score_scene.options(closed_right, ()))

    open_right = vision_score_scene.Scene(
        "atlas", (vision_score_scene.Target("node", (740, 220)),), inventory_closed=False
    )
    assert not any(c.label == "node" for c in vision_score_scene.options(open_right, ()))

    supply = vision_waystone_supply.WaystoneSupply(".")
    reader = SimpleNamespace(frame=frame, original=frame)
    monkeypatch.setattr(vision_score_scene, "stash_border_only", lambda *a: True)
    monkeypatch.setattr(vision_waystone_supply, "stash_tier_slot", lambda *a: ((41, 97), 1, True))
    monkeypatch.setattr(vision_waystone_supply, "_bag_stock", lambda *a: (0, 40, ()))
    stash_empty = vision_score_scene.Scene("stash", (vision_score_scene.Target("close", (294, 35)),), signals=("personal",))
    obs_empty = vision_waystone_supply.observe_supply_scene(
        supply, reader, frame, stash_empty, (294, 35), "채팅 입력창", True, "HideoutShrine:1", 5.0
    )
    assert any(t.name == "close" for t in obs_empty.targets)

    adapter = vision_actions.VisionActions()
    worker = lambda cmd, p: {"ok": True, **p} if cmd == "vision_hold" else {"ok": True}
    shot = {"client": (0, 0, 960, 576)}
    bindings = {87: "move_up", 1: "mouse_left", 2: "mouse_right", 81: "skill_5", 82: "skill_6"}
    for _ in range(30):
        assert adapter.step_sustained(
            {"keys": ["mouse_left"], "cursor": [0.5, 0.5], "confidence": 0.9},
            shot=shot, frame=frame, bindings=bindings, allow=lambda: True, worker=worker,
        )

    sent_clicks = []
    monkeypatch.setattr(vision_session.demo, "_down", lambda vk: False)
    monkeypatch.setattr(vision_session, "_cursor_position", lambda: (100, 100))
    vision_session._dispatch(
        lambda cmd, p: sent_clicks.append((cmd, p)) or {"ok": True},
        vision_session.threading.Event(),
        "click",
        {"button": "left", "x": 480, "y": 200, "aimed": True, "holdMs": 40},
    )
    assert len(sent_clicks) == 1


def test_field_probabilities_not_distorted_by_interface_value_or_grouped_directions(tmp_path, monkeypatch):
    frame = np.zeros((576, 960, 3), np.uint8)
    scene = vision_score_scene.Scene(
        "field",
        (vision_score_scene.Target("button", (750, 520)),),
        life=1.0,
        offset=(140, 120),
        inventory_closed=True,
    )
    bound = {
        "move_up": "move_up",
        "move_down": "move_down",
        "move_left": "move_left",
        "move_right": "move_right",
        "skill_8": "Escape_Shot",
    }
    opts = vision_score_scene.options(scene, bound)
    _, mat = vision_score_scene.features(frame, scene, opts, [0.0] * 96, None)
    groups = vision_score_scene.action_groups(mat)
    se_indices = [i for i, o in enumerate(opts) if o.keys == ("move_down", "move_right")]
    n_indices = [i for i, o in enumerate(opts) if o.keys == ("move_up",)]
    assert len(se_indices) == 2 and len(n_indices) == 2
    assert np.array_equal(groups[se_indices[0]], groups[se_indices[1]])
    assert not np.array_equal(groups[se_indices[0]], groups[n_indices[0]])

    enc = SimpleNamespace(encode=lambda f: np.zeros(96, np.float32))
    run = vision_score_run.ScoreRun(tmp_path, enc, "no_field_iv")
    try:
        iv_called = []
        monkeypatch.setattr(run.interface, "estimate", lambda *a, **kw: iv_called.append(a) or ())
        no_portal_scene = vision_score_scene.Scene(
            "field",
            (),
            life=1.0,
            offset=(140, 120),
            inventory_closed=True,
        )
        offer_no_portal = run.offer(
            frame, scene=no_portal_scene, captured=6.0, zone="MapField:1", kind="combat", atlas=True, deaths=0, bound=bound
        )
        assert offer_no_portal is not None
        assert iv_called == []
        run.ack(offer_no_portal, True, 6.03)
        offer = run.offer(
            frame, scene=scene, captured=10.0, zone="MapField:1", kind="combat", atlas=True, deaths=0, bound=bound
        )
        assert offer is not None
        assert len(iv_called) == 1
        x, a = vision_score_scene.features(frame, scene, opts, [0.0] * 96, None)
        btn_idx = next(i for i, o in enumerate(opts) if o.label == "button")
        esc_idx = next(i for i, o in enumerate(opts) if o.keys == ("skill_8",))
        for _ in range(16):
            run.policy.update(x, a[se_indices[0]], 0.35, x, a)
            run.policy.update(x, a[btn_idx], -0.25, x, a)
            run.policy.update(x, a[esc_idx], -0.15, x, a)
        probs = run.policy.probabilities(x, a)
        assert sum(probs[i] for i in se_indices) > probs[btn_idx] * 4
        assert sum(probs[i] for i in se_indices) > probs[esc_idx] * 3
    finally:
        run.close()


def test_non_combat_whiff_escape_shot_and_duplicate_buff_penalized(tmp_path, monkeypatch):
    enc = SimpleNamespace(encode=lambda f: np.zeros(96, np.float32))
    frame = np.zeros((576, 960, 3), np.uint8)
    for case in ("escape_shot", "empty_ice", "dup_ice", "dup_barrage"):
        run = vision_score_run.ScoreRun(tmp_path / case, enc, case)
        try:
            controls = {
                "move_down": "move_down",
                "mouse_right": "Ice_Shot",
                "skill_2": "Ice-Tipped_Arrows",
                "skill_5": "Barrage",
                "skill_8": "Escape_Shot",
            }
            if case == "dup_ice":
                target_keys = ("skill_2",)
            elif case == "dup_barrage":
                target_keys = ("skill_5",)
            elif case == "escape_shot":
                target_keys = ("skill_8",)
            else:
                target_keys = ("mouse_right",)
            sc1 = vision_score_scene.Scene("field", life=1.0, mana=1.0, bars=())
            opts = vision_score_scene.options(sc1, controls)
            if case == "empty_ice":
                pick = 0
            else:
                pick = next(i for i, o in enumerate(opts) if o.keys == target_keys)
            monkeypatch.setattr(run.policy, "choose", lambda *a, idx=pick: idx)
            if case == "escape_shot":
                monkeypatch.setattr(
                    vision_score_run.Exploration,
                    "observe",
                    lambda self, *a, **kw: (setattr(self, "shift", 12 + 0j) or 0.0),
                )
            if case in ("dup_ice", "dup_barrage"):
                init_offer = run.offer(
                    frame, scene=sc1, captured=9.0, zone="MapWhiff:1", kind="combat", atlas=True, deaths=0, bound=controls
                )
                run.ack(init_offer, True, 9.05)
            offer = run.offer(
                frame, scene=sc1, captured=10.0, zone="MapWhiff:1", kind="combat", atlas=True, deaths=0, bound=controls
            )
            if case == "empty_ice":
                from dataclasses import replace as _replace
                offer = _replace(offer, action=vision_score_scene.Option("play", ("mouse_right",), (560, 220)))
                run.proposal = offer
            run.ack(offer, True, 10.05)
            sc2 = vision_score_scene.Scene("field", life=1.0, mana=0.92, bars=())
            run.offer(
                frame, scene=sc2, captured=11.0, zone="MapWhiff:1", kind="combat", atlas=True, deaths=0, bound=controls
            )
            assert run.last_rewards.get("whiff", 0.0) <= -0.15
        finally:
            run.close()


def test_frontier_one_frame_miss_preserved_and_narrow_loop_penalized():
    from play_runtime.vision_expedition import Exploration

    reader = vision_score_scene.Reader()
    assert reader.track_frontier(((40, 60),)) == (40, 60)
    assert reader.track_frontier(()) == (40, 60)
    assert reader.track_frontier(()) is None

    rng = np.random.default_rng(9)
    world = (rng.integers(20, 220, (576, 1200, 3), dtype=np.uint8))
    tour = Exploration()
    scores = []
    for i in range(24):
        shift_x = 12 if i % 2 == 0 else 0
        scores.append(tour.observe(world[:, shift_x:shift_x + 960].copy(), 0.25, danger=False))
    assert any(s <= -0.14 for s in scores)


def test_portal_roles_separated_in_features_and_incomplete_portal_button_penalized(tmp_path, monkeypatch):
    from play_runtime.vision_score_policy import ScorePolicy

    frame = np.zeros((576, 960, 3), np.uint8)
    inc_scene = vision_score_scene.Scene(
        "field",
        (vision_score_scene.Target("ring", (500, 220)), vision_score_scene.Target("button", (750, 520))),
        life=1.0,
    )
    comp_scene = vision_score_scene.Scene(
        "field",
        (vision_score_scene.Target("ring", (500, 220)),),
        life=1.0,
        signals=("map_cleared",),
    )
    hub_scene = vision_score_scene.Scene(
        "hideout",
        (vision_score_scene.Target("ring", (480, 220)),),
        inventory_closed=True,
    )
    inc_opts = vision_score_scene.options(inc_scene, ())
    comp_opts = vision_score_scene.options(comp_scene, ())
    hub_opts = vision_score_scene.options(hub_scene, ())
    x_inc, a_inc = vision_score_scene.features(frame, inc_scene, inc_opts, [0.0] * 96, None)
    x_comp, a_comp = vision_score_scene.features(frame, comp_scene, comp_opts, [0.0] * 96, None)
    x_hub, a_hub = vision_score_scene.features(frame, hub_scene, hub_opts, [0.0] * 96, None)

    inc_ring = a_inc[next(i for i, o in enumerate(inc_opts) if o.label == "ring" and o.duration == 0.58)]
    inc_btn = a_inc[next(i for i, o in enumerate(inc_opts) if o.label == "button" and o.duration == 0.58)]
    comp_ring = a_comp[next(i for i, o in enumerate(comp_opts) if o.label == "ring" and o.duration == 0.58)]
    hub_ring = a_hub[next(i for i, o in enumerate(hub_opts) if o.label == "ring" and o.duration == 0.58)]

    assert not np.array_equal(inc_ring, comp_ring)
    assert not np.array_equal(inc_ring, hub_ring)
    assert not np.array_equal(inc_btn, inc_ring)

    pol = ScorePolicy(
        tmp_path / "roles",
        vision_score_scene.STATE_DIM,
        vision_score_scene.ACTION_DIM,
        group_by=vision_score_scene.action_groups,
        targets=vision_score_scene.TARGET_SLICE,
        seed=5,
    )
    for _ in range(12):
        pol.update(x_hub, hub_ring, 3.0, x_inc, a_inc)
        pol.update(x_inc, inc_ring, -2.25, x_hub, a_hub)
    assert pol.values(x_hub, hub_ring[None, :])[0] > 0.2
    assert pol.values(x_inc, inc_ring[None, :])[0] < -0.2

    enc = SimpleNamespace(encode=lambda f: np.zeros(96, np.float32))
    run = vision_score_run.ScoreRun(tmp_path / "btn_waste", enc, "btn_waste")
    try:
        run.book.private_hub = "HideoutShrine:1"
        run.book.observe("HideoutShrine:1", "hideout", False, 0, set())
        run.book.observe("MapInc:1", "combat", True, 0, set())
        opts = vision_score_scene.options(inc_scene, ())
        btn_idx = next(i for i, o in enumerate(opts) if o.label == "button" and o.duration == 0.58)
        monkeypatch.setattr(run.policy, "choose", lambda *a: btn_idx)
        offer = run.offer(
            frame, scene=inc_scene, captured=10.0, zone="MapInc:1", kind="combat", atlas=True, deaths=0, bound=()
        )
        run.ack(offer, True, 10.05)
        run.offer(
            frame, scene=inc_scene, captured=11.0, zone="MapInc:1", kind="combat", atlas=True, deaths=0, bound=()
        )
        assert run.last_rewards.get("portal_waste", 0.0) <= -0.25

        ring_idx = next(i for i, o in enumerate(opts) if o.label == "ring" and o.duration == 0.58)
        monkeypatch.setattr(run.policy, "choose", lambda *a: ring_idx)
        exit_offer = run.offer(
            frame, scene=inc_scene, captured=12.0, zone="MapInc:1", kind="combat", atlas=True, deaths=0, bound=()
        )
        run.ack(exit_offer, True, 12.05)
        hub_offer = run.offer(
            frame, scene=hub_scene, captured=14.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=()
        )
        assert "early_exit_pending" in hub_offer.signals
        hub_opts_rt = vision_score_scene.options(hub_scene, ())
        hub_ring_idx = next(i for i, o in enumerate(hub_opts_rt) if o.label == "ring" and o.duration == 0.58)
        monkeypatch.setattr(run.policy, "choose", lambda *a: hub_ring_idx)
        re_offer = run.offer(
            frame, scene=hub_scene, captured=15.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=()
        )
        run.ack(re_offer, True, 15.05)
        run.offer(
            frame, scene=inc_scene, captured=17.0, zone="MapInc:1", kind="combat", atlas=True, deaths=0, bound=()
        )
        assert run.last_rewards.get("repeat_map", 0.0) <= -0.3
    finally:
        run.close()


def test_full_life_flask_waste_penalized_and_cross_feature_separates_full_vs_need(tmp_path, monkeypatch):
    from play_runtime.vision_score_policy import ScorePolicy

    frame = np.zeros((576, 960, 3), np.uint8)
    full_scene = vision_score_scene.Scene("field", life=1.0, life_lost=0.0, signals=("flask_liquid", "life_confirmed"))
    need_scene = vision_score_scene.Scene("field", life=0.40, life_lost=0.60, signals=("flask_liquid", "life_confirmed"))
    opts_full = vision_score_scene.options(full_scene, {"flask": ""})
    opts_need = vision_score_scene.options(need_scene, {"flask": ""})
    x_full, a_full = vision_score_scene.features(frame, full_scene, opts_full, [0.0] * 96, None)
    x_need, a_need = vision_score_scene.features(frame, need_scene, opts_need, [0.0] * 96, None)
    f_idx_full = next(i for i, o in enumerate(opts_full) if o.keys == ("flask",))
    f_idx_need = next(i for i, o in enumerate(opts_need) if o.keys == ("flask",))
    assert not np.array_equal(a_full[f_idx_full], a_need[f_idx_need])

    pol = ScorePolicy(tmp_path / "flask_sep", vision_score_scene.STATE_DIM, vision_score_scene.ACTION_DIM, seed=11)
    for _ in range(12):
        pol.update(x_need, a_need[f_idx_need], 0.45, x_need, a_need)
        pol.update(x_full, a_full[f_idx_full], -0.35, x_full, a_full)
    assert pol.values(x_need, a_need[f_idx_need:f_idx_need + 1])[0] > 0.1
    assert pol.values(x_full, a_full[f_idx_full:f_idx_full + 1])[0] < -0.1

    enc = SimpleNamespace(encode=lambda f: np.zeros(96, np.float32))
    run = vision_score_run.ScoreRun(tmp_path / "flask_waste", enc, "flask_waste")
    try:
        monkeypatch.setattr(run.policy, "choose", lambda *a: f_idx_full)
        offer = run.offer(
            frame, scene=full_scene, captured=10.0, zone="MapFlask:1", kind="combat", atlas=True, deaths=0, bound={"flask": ""}
        )
        run.ack(offer, True, 10.05)
        assert "recovery" not in run.ui_actions
        run.offer(
            frame, scene=full_scene, captured=11.0, zone="MapFlask:1", kind="combat", atlas=True, deaths=0, bound={"flask": ""}
        )
        assert run.last_rewards.get("flask_waste", 0.0) <= -0.35
    finally:
        run.close()

    for s_dim in (169, 172, 177, 186, 188, 191):
        for a_dim in (42, 43, 49, 50):
            compat_dir = tmp_path / f"compat_{s_dim}_{a_dim}"
            old = ScorePolicy(compat_dir, s_dim, a_dim, seed=3)
            sx = np.zeros(s_dim, np.float32)
            sa = np.zeros(a_dim, np.float32)
            old.update(sx, sa, 0.5, sx, sa[None, :])
            old.save()
            loaded_run = vision_score_run.ScoreRun(compat_dir.parent / f"run_{s_dim}_{a_dim}", enc, "compat")
            loaded_run.policy = ScorePolicy(
                compat_dir,
                vision_score_scene.STATE_DIM,
                vision_score_scene.ACTION_DIM,
                group_by=vision_score_scene.action_groups,
                targets=vision_score_scene.TARGET_SLICE,
                previous_dim=(
                    vision_score_scene.PRE_MAP_STATE_DIM,
                    vision_score_scene.PRE_MAP_STATE_DIM + 19,
                    191,
                ),
                previous_action_dim=(42, 43, 49, 50),
            )
            assert loaded_run.policy.updates == 1
            loaded_run.close()


def test_scene_none_with_empty_detail_always_releases_held_inputs(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(tmp_path.parent))
    from pathlib import Path
    from tests.test_vision_liveness_session import _make_liveness_env
    from play_runtime.vision_score_policy import ScorePolicy

    step = [0]
    mid_dispatched = []
    env_box = []
    def frame_read(rseq, timeout, after, counter, pred_seq, clock, wall, advance, cancel):
        if step[0] >= 2:
            mid_dispatched[:] = [a for a, _ in env_box[0].dispatched]
            cancel._vision_cancel_reason = "manual_stop"
            cancel.set()
            raise vision_session._Stop("done", code="manual_stop", category="", cancel_reason="manual_stop")
        step[0] += 1
        advance(0.1)
        fid = counter()
        img = np.zeros((576, 960, 3), np.uint8)
        img[130:430, 320:700] = (40 + fid * 37, 80, 120)
        return dict(ok=True, gameHwnd=777, cropFallback=False, captureStart=clock[0], frameId=fid), img

    env = _make_liveness_env(
        tmp_path,
        monkeypatch,
        predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}] * 4,
        read_fn=frame_read,
        max_waits=4,
    )
    env_box.append(env)
    monkeypatch.setattr(
        ScorePolicy,
        "choose",
        lambda self, s, actions, *adj: (setattr(self, "chosen_probability", 1.0) or next(i for i, row in enumerate(actions) if row[1] > 0.5)),
    )
    orig_read = vision_score_scene.Reader.read
    read_calls = [0]
    def second_frame_none(self, frame, kind, detail, cursor, atlas, poll_banner, *, private_hub=False, map_pool=None):
        read_calls[0] += 1
        if read_calls[0] >= 2:
            return None
        return orig_read(self, frame, kind, detail, cursor, atlas, poll_banner, private_hub=private_hub, map_pool=map_pool)

    monkeypatch.setattr(vision_score_scene.Reader, "read", second_frame_none)
    monkeypatch.setattr(vision_session, "_score_frame_safety", lambda *a, **kw: "")
    vision_session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)
    assert "vision_hold" in mid_dispatched
    assert "vision_release" in mid_dispatched


def test_death_banner_without_revive_button_returns_none_not_field(monkeypatch):
    reader = vision_score_scene.Reader()
    frame = np.zeros((576, 960, 3), np.uint8)
    reader.bind(frame, frame, 1.0)
    monkeypatch.setattr(vision_score_scene.vision_io_core, "estimate_hp_mp_ratio_bgr", lambda *a: (0.0, 0.5))
    monkeypatch.setattr(vision_score_scene.vision_io_core, "_banner_visible", lambda *a: True)
    monkeypatch.setattr(reader, "region", lambda *a, **kw: [{"text": "사망했습니다", "x": 10, "y": 10, "w": 80, "h": 20}])
    monkeypatch.setattr(vision_score_scene, "overhead_bars", lambda *a: ())
    monkeypatch.setattr(vision_score_scene, "frontier_offsets", lambda *a: ())
    monkeypatch.setattr(vision_score_scene, "portal_button", lambda *a: None)
    monkeypatch.setattr(vision_score_scene, "rings", lambda *a: [])
    monkeypatch.setattr(vision_score_scene.vision_io_core, "flat_drop_plates", lambda *a: ())

    assert reader.read(frame, "combat", "", None, True, True) is None


def test_whiff_penalizes_zero_enemy_non_combat_skills_and_exempts_combat(tmp_path, monkeypatch):
    enc = SimpleNamespace(encode=lambda f: np.zeros(96, np.float32))
    frame = np.zeros((576, 960, 3), np.uint8)
    controls = {
        "move_down": "move_down",
        "skill_2": "Ice-Tipped_Arrows",
        "skill_5": "Barrage",
        "skill_8": "Escape_Shot",
    }
    for case in ("first_ice", "first_barrage", "progress_escape"):
        run = vision_score_run.ScoreRun(tmp_path / case, enc, case)
        try:
            key = ("skill_2",) if case == "first_ice" else ("skill_5",) if case == "first_barrage" else ("skill_8",)
            sc1 = vision_score_scene.Scene("field", life=1.0, mana=1.0, bars=())
            opts = vision_score_scene.options(sc1, controls)
            pick = next(i for i, o in enumerate(opts) if o.keys == key)
            monkeypatch.setattr(run.policy, "choose", lambda *a, idx=pick: idx)
            if case == "progress_escape":
                monkeypatch.setattr(vision_score_run.Exploration, "observe", lambda self, *a, **kw: 0.25)
            offer = run.offer(
                frame, scene=sc1, captured=10.0, zone="MapPrep:1", kind="combat", atlas=True, deaths=0, bound=controls
            )
            run.ack(offer, True, 10.05)
            sc2 = vision_score_scene.Scene("field", life=1.0, mana=0.92, bars=())
            run.offer(
                frame, scene=sc2, captured=11.0, zone="MapPrep:1", kind="combat", atlas=True, deaths=0, bound=controls
            )
            assert run.last_rewards.get("whiff", 0.0) <= -0.15

            sc_fight = vision_score_scene.Scene("field", life=1.0, mana=0.92, bars=((440, 210, 40),))
            fight_offer = run.offer(
                frame, scene=sc_fight, captured=12.0, zone="MapPrep:1", kind="combat", atlas=True, deaths=0, bound=controls
            )
            run.ack(fight_offer, True, 12.05)
            run.offer(
                frame, scene=sc2, captured=13.0, zone="MapPrep:1", kind="combat", atlas=True, deaths=0, bound=controls
            )
            assert run.last_rewards.get("whiff", 0.0) == 0.0
        finally:
            run.close()


def test_unused_legacy_helpers_removed_and_root_tmp_clean():
    from pathlib import Path

    assert not hasattr(vision_session, "_preserve_combat_combo_keys")
    assert not hasattr(vision_session, "_should_trigger_atlas_hunt_return")
    repo_root = Path(__file__).resolve().parents[1]
    assert not list(repo_root.glob("pytest-hp-*"))
