from play_runtime.vision_atlas_mapping import (
    CleanupAction,
    CleanupItem,
    WaystoneCandidate,
    classify_cleanup_item,
    is_atlas_mapping_goal,
)


def test_is_atlas_mapping_goal_detection():
    assert is_atlas_mapping_goal("아틀라스 지도 매핑 및 사냥 (은신처나 마을에서는 지도장치를 열고...)") is True
    assert is_atlas_mapping_goal("지도장치 열기") is True
    assert is_atlas_mapping_goal("액트 2 보스 처치") is False
    assert is_atlas_mapping_goal("") is False


def test_classify_cleanup_item_rules():
    assert classify_cleanup_item(CleanupItem("과부우박 활", "Bow", "unique")) == CleanupAction.PROTECT
    assert classify_cleanup_item(CleanupItem("15등급 웨이스트스톤", "Waystone")) == CleanupAction.PROTECT
    assert classify_cleanup_item(CleanupItem("생명력 플라스크", "Flask")) == CleanupAction.PROTECT
    assert classify_cleanup_item(CleanupItem("장착 반지", "Ring", "rare", equipped=True)) == CleanupAction.PROTECT
    assert classify_cleanup_item(CleanupItem("엑잘티드 오브", "Currency", "currency")) == CleanupAction.STASH
    assert classify_cleanup_item(CleanupItem("고유 갑옷", "Body Armour", "unique")) == CleanupAction.STASH
    assert classify_cleanup_item(CleanupItem("얼음 화살 스킬 젬", "Gem", "gem")) == CleanupAction.STASH
    assert classify_cleanup_item(CleanupItem("잡다한 레어 장갑", "Gloves", "rare")) == CleanupAction.SELL


def test_anchors_loader_and_equipped_danger_zone_hard_block():
    from play_runtime.vision_atlas_mapping import (
        is_point_in_equipped_danger_zone,
        load_atlas_ui_anchors,
        validate_click_point_safety,
    )

    anchors = load_atlas_ui_anchors()
    assert "atlas_ui" in anchors
    assert "reachable_blue_nodes_norm" in anchors["atlas_ui"]
    assert "activate_button_norm" in anchors["atlas_ui"]

    assert is_point_in_equipped_danger_zone(0.80, 0.30, anchors) is True
    ok, reason = validate_click_point_safety(0.80, 0.30, anchors)
    assert ok is False and reason == "equipped_danger_zone_blocked"

    ok2, reason2 = validate_click_point_safety(0.432, 0.695, anchors, destroy_confirm_open=True)
    assert ok2 is False and reason2 == "destroy_confirm_open"

    ok3, reason3 = validate_click_point_safety(0.432, 0.695, anchors)
    assert ok3 is True and reason3 == "ok"


def test_build_atlas_observation_from_frame_conservative_and_bgra():
    import numpy as np
    from play_runtime.vision_atlas_mapping import (
        build_atlas_observation_from_frame,
        load_atlas_ui_anchors,
    )

    anchors = load_atlas_ui_anchors()

    dark = np.zeros((576, 960, 4), dtype=np.uint8)
    obs_dark = build_atlas_observation_from_frame(dark, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anchors)
    assert obs_dark.atlas_ui_open is False
    assert obs_dark.atlas_nodes == ()
    assert obs_dark.map_device_point is None

    bgra = np.full((576, 960, 4), 20, dtype=np.uint8)
    bgra[:, :, 3] = 255
    nx, ny = anchors["atlas_ui"]["reachable_blue_nodes_norm"][0]
    px, py = int(round(nx * 960)), int(round(ny * 576))
    bgra[py - 6 : py + 7, px - 6 : px + 7, :3] = (230, 210, 60)
    ax0, ay0, ax1, ay1 = anchors["atlas_ui"]["activate_button_bounds_norm"]
    bgra[int(ay0 * 576) : int(ay1 * 576), int(ax0 * 960) : int(ax1 * 960), :3] = (40, 150, 210)

    obs_ui = build_atlas_observation_from_frame(bgra, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anchors)
    assert obs_ui.atlas_ui_open is True
    assert len(obs_ui.atlas_nodes) >= 1
    assert obs_ui.activate_button_point is not None


def test_trade_anchors_and_select_preferred_waystone():
    from play_runtime.vision_atlas_mapping import (
        load_atlas_ui_anchors,
        select_preferred_waystone,
        validate_click_point_safety,
    )

    anchors = load_atlas_ui_anchors()
    shop_tab = anchors["npc_merchant_shop"]["tab_shop_listing_norm"]
    search_btn = anchors["slash_in_game_market"]["search_button_norm"]
    assert validate_click_point_safety(shop_tab[0], shop_tab[1], anchors)[0] is True
    assert validate_click_point_safety(search_btn[0], search_btn[1], anchors)[0] is True

    pool = (
        WaystoneCandidate("inventory", 10.0, 10.0, "1등급 웨이스트스톤", "Waystone", tier=1, monster_level=65),
        WaystoneCandidate("inventory", 20.0, 10.0, "3등급 웨이스트스톤", "Waystone", tier=3, monster_level=67),
        WaystoneCandidate("inventory", 30.0, 10.0, "10등급 웨이스트스톤", "Waystone", tier=10, monster_level=74),
    )
    chosen = select_preferred_waystone(pool, safe_max_tier=3)
    assert chosen is not None and chosen.tier == 3


def _make_synthetic_atlas_top_chrome(bgra):
    h, w = bgra.shape[:2]
    y0, y1 = int(0.038 * h), int(0.068 * h)
    x0, x1 = int(0.43 * w), int(0.57 * w)
    bgra[y0:y1, x0:x1, :3] = (75, 120, 150)
    bgra[y0 + 3 : y1 - 3, x0 + 10 : x1 - 10 : 3, :3] = (180, 215, 240)
    cy0, cy1 = int(0.042 * h), int(0.068 * h)
    cx0, cx1 = int(0.618 * w), int(0.635 * w)
    bgra[cy0:cy1, cx0:cx1, :3] = (15, 20, 40)
    bgra[cy0 + 4 : cy1 - 4, cx0 + 4 : cx1 - 4, :3] = (30, 50, 210)


def test_dynamic_map_device_detection():
    import numpy as np
    from play_runtime.vision_atlas_mapping import build_atlas_observation_from_frame, load_atlas_ui_anchors

    anc = load_atlas_ui_anchors()
    bgra = np.full((694, 1280, 4), (25, 28, 45, 255), dtype=np.uint8)
    wx, wy = int(0.50 * 1280), int(0.45 * 694)
    bgra[wy - 14 : wy + 14, wx - 14 : wx + 14, :3] = (190, 240, 255)
    ex, ey = int(0.35 * 1280), int(0.46 * 694)
    bgra[ey - 8 : ey + 8, ex - 8 : ex + 8, :3] = (180, 235, 250)

    obs = build_atlas_observation_from_frame(bgra, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs.atlas_ui_open is False
    assert obs.map_device_point is not None
    assert abs(obs.map_device_point[0] - 0.35) < 0.03
    assert abs(obs.map_device_point[1] - 0.488) < 0.04


def test_panned_atlas_top_chrome_and_dynamic_blue_nodes_and_waystone_panel():
    import numpy as np
    from play_runtime.vision_atlas_mapping import (
        build_atlas_observation_from_frame,
        is_point_in_equipped_danger_zone,
        load_atlas_ui_anchors,
    )

    anc = load_atlas_ui_anchors()
    h, w = 694, 1280
    bgra = np.full((h, w, 4), (35, 30, 12, 255), dtype=np.uint8)
    _make_synthetic_atlas_top_chrome(bgra)
    bx, by = int(0.22 * w), int(0.65 * h)
    bgra[by - 6 : by + 6, bx - 6 : bx + 6, :3] = (235, 195, 70)

    obs_atlas = build_atlas_observation_from_frame(bgra, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs_atlas.atlas_ui_open is True
    assert obs_atlas.atlas_node_selected is False
    assert any(abs(n.x - 0.22) < 0.02 and abs(n.y - 0.65) < 0.02 for n in obs_atlas.atlas_nodes)

    panel = bgra.copy()
    panel[int(0.068 * h) : int(0.100 * h), int(0.77 * w) : int(0.90 * w), :3] = (85, 130, 155)
    panel[int(0.072 * h) : int(0.096 * h), int(0.78 * w) : int(0.89 * w) : 3, :3] = (190, 220, 245)
    panel[int(0.070 * h) : int(0.098 * h), int(0.972 * w) : int(0.990 * w), :3] = (15, 20, 40)
    panel[int(0.075 * h) : int(0.093 * h), int(0.976 * w) : int(0.986 * w), :3] = (30, 50, 210)
    gx0, gy0, gx1, gy1 = anc["atlas_ui"]["inventory_panel"]["inventory_12x5_grid_bounds_norm"]
    panel[int(gy0 * h) : int(gy1 * h), int(gx0 * w) : int(gx1 * w), :3] = (6, 6, 6)
    cw, ch = (gx1 - gx0) / 12.0, (gy1 - gy0) / 5.0
    s0x0, s0y0 = int((gx0 + 0.15 * cw) * w), int((gy0 + 0.15 * ch) * h)
    s0x1, s0y1 = int((gx0 + 0.85 * cw) * w), int((gy0 + 0.85 * ch) * h)
    panel[s0y0:s0y1, s0x0:s0x1, :3] = (60, 80, 95)
    panel[s0y0 + 3 : s0y1 - 3, s0x0 + 3 : s0x1 - 3 : 2, :3] = (190, 210, 230)
    wx0, wy0, wx1, wy1 = anc["atlas_ui"]["waystone_device_2x2_bounds_norm"]
    panel[int(wy0 * h) : int(wy1 * h), int(wx0 * w) : int(wx1 * w), :3] = (7, 7, 8)
    ax0, ay0, ax1, ay1 = anc["atlas_ui"]["activate_button_bounds_norm"]
    panel[int(ay0 * h) : int(ay1 * h), int(ax0 * w) : int(ax1 * w), :3] = (32, 33, 34)
    panel[int(ay0 * h) + 5 : int(ay1 * h) - 5, int(ax0 * w) + 12 : int(ax1 * w) - 12 : 3, :3] = (175, 175, 175)

    obs_panel = build_atlas_observation_from_frame(panel, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs_panel.atlas_ui_open is True
    assert obs_panel.atlas_node_selected is True
    assert obs_panel.waystone_inserted is False
    assert obs_panel.activate_button_enabled is False
    assert obs_panel.activate_button_point is None
    assert obs_panel.candidates == ()
    assert len(obs_panel.unidentified_slots) == 1
    assert not is_point_in_equipped_danger_zone(*obs_panel.unidentified_slots[0], anc)


def test_atlas_worker_heartbeats_updates_both_status_and_stream_files(tmp_path):
    import json
    import threading
    from types import SimpleNamespace
    from play_runtime import vision_session

    status_file = tmp_path / "reflex_bot_status.json"
    stream_file = tmp_path / "continuous_stream_status.json"

    def write_json_safe(path, data):
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return True

    fake_bot = SimpleNamespace(
        STATUS_FILE=status_file,
        STREAM_STATUS_FILE=stream_file,
        write_json_safe=write_json_safe,
    )
    cancel = threading.Event()
    sample = {"pid": 1234, "running": True, "mode": "vision", "frameId": 42}
    ts = vision_session._write_atlas_worker_heartbeats(
        fake_bot,
        sample,
        cancel,
        stop_label="정지",
        mode_label="연습",
        now=1700000123.5,
    )
    assert ts == 1700000123.5
    s_data = json.loads(status_file.read_text(encoding="utf-8"))
    st_data = json.loads(stream_file.read_text(encoding="utf-8"))
    assert s_data["updatedAt"] == 1700000123.5 and s_data["running"] is True
    assert st_data["ts"] == 1700000123.5 and st_data["frameId"] == 42


def test_client_frame_960x576_atlas_top_chrome_and_y_offset_detection():
    import numpy as np
    from play_runtime.vision_atlas_mapping import (
        _to_client_y,
        build_atlas_observation_from_frame,
        is_point_in_equipped_danger_zone,
        load_atlas_ui_anchors,
    )

    anc = load_atlas_ui_anchors()
    h, w = 576, 960
    bgra = np.full((h, w, 4), (35, 30, 12, 255), dtype=np.uint8)
    y0, y1 = int(0.012 * h), int(0.044 * h)
    x0, x1 = int(0.43 * w), int(0.57 * w)
    bgra[y0:y1, x0:x1, :3] = (75, 115, 145)
    bgra[y0 + 2 : y1 - 2, x0 + 8 : x1 - 8 : 3, :3] = (180, 215, 240)
    cy0, cy1 = int(0.015 * h), int(0.038 * h)
    cx0, cx1 = int(0.618 * w), int(0.635 * w)
    bgra[cy0:cy1, cx0:cx1, :3] = (15, 20, 40)
    bgra[cy0 + 2 : cy1 - 2, cx0 + 2 : cx1 - 2, :3] = (30, 50, 210)
    bx, by = int(0.28 * w), int(0.52 * h)
    bgra[by - 5 : by + 5, bx - 5 : bx + 5, :3] = (235, 195, 70)

    ihy0, ihy1 = _to_client_y(0.068), _to_client_y(0.100)
    ixy0, ixy1 = _to_client_y(0.070), _to_client_y(0.098)
    bgra[int(ihy0 * h) : int(ihy1 * h), int(0.77 * w) : int(0.90 * w), :3] = (85, 130, 155)
    bgra[int(ihy0 * h) + 2 : int(ihy1 * h) - 2, int(0.78 * w) : int(0.89 * w) : 3, :3] = (190, 220, 245)
    bgra[int(ixy0 * h) : int(ixy1 * h), int(0.972 * w) : int(0.990 * w), :3] = (15, 20, 40)
    bgra[int(ixy0 * h) + 2 : int(ixy1 * h) - 2, int(0.976 * w) : int(0.986 * w), :3] = (30, 50, 210)
    gx0, gy0, gx1, gy1 = anc["atlas_ui"]["inventory_panel"]["inventory_12x5_grid_bounds_norm"]
    gy0, gy1 = _to_client_y(gy0), _to_client_y(gy1)
    bgra[int(gy0 * h) : int(gy1 * h), int(gx0 * w) : int(gx1 * w), :3] = (6, 6, 6)
    cw, ch = (gx1 - gx0) / 12.0, (gy1 - gy0) / 5.0
    s0x0, s0y0 = int((gx0 + 0.15 * cw) * w), int((gy0 + 0.15 * ch) * h)
    s0x1, s0y1 = int((gx0 + 0.85 * cw) * w), int((gy0 + 0.85 * ch) * h)
    bgra[s0y0:s0y1, s0x0:s0x1, :3] = (60, 80, 95)
    bgra[s0y0 + 2 : s0y1 - 2, s0x0 + 2 : s0x1 - 2 : 2, :3] = (190, 210, 230)

    wx0, wy0, wx1, wy1 = anc["atlas_ui"]["waystone_device_2x2_bounds_norm"]
    wy0, wy1 = _to_client_y(wy0), _to_client_y(wy1)
    bgra[int(wy0 * h) : int(wy1 * h), int(wx0 * w) : int(wx1 * w), :3] = (7, 7, 8)

    ax0, ay0, ax1, ay1 = anc["atlas_ui"]["activate_button_bounds_norm"]
    ay0, ay1 = _to_client_y(ay0), _to_client_y(ay1)
    bgra[int(ay0 * h) : int(ay1 * h), int(ax0 * w) : int(ax1 * w), :3] = (32, 33, 34)
    bgra[int(ay0 * h) + 3 : int(ay1 * h) - 3, int(ax0 * w) + 8 : int(ax1 * w) - 8 : 3, :3] = (175, 175, 175)

    obs = build_atlas_observation_from_frame(bgra, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs.atlas_ui_open is True
    assert obs.atlas_node_selected is True
    assert obs.waystone_inserted is False
    assert obs.activate_button_enabled is False
    assert len(obs.atlas_nodes) >= 1
    assert obs.candidates == ()
    assert len(obs.unidentified_slots) == 1
    assert not is_point_in_equipped_danger_zone(*obs.unidentified_slots[0], anc)


def test_dark_ocean_background_no_false_panel_or_inventory():
    import numpy as np
    from play_runtime.vision_atlas_mapping import build_atlas_observation_from_frame, load_atlas_ui_anchors

    anc = load_atlas_ui_anchors()
    h, w = 576, 960
    bgra = np.full((h, w, 4), (10, 10, 8, 255), dtype=np.uint8)
    y0, y1 = int(0.012 * h), int(0.044 * h)
    bgra[y0:y1, int(0.43 * w) : int(0.57 * w), :3] = (75, 115, 145)
    bgra[y0 + 2 : y1 - 2, int(0.44 * w) : int(0.56 * w) : 3, :3] = (180, 215, 240)
    bgra[int(0.015 * h) : int(0.038 * h), int(0.618 * w) : int(0.635 * w), :3] = (15, 20, 40)
    bgra[int(0.019 * h) : int(0.034 * h), int(0.622 * w) : int(0.631 * w), :3] = (30, 50, 210)
    bgra[int(0.52 * h) : int(0.56 * h), int(0.40 * w) : int(0.43 * w), :3] = (170, 170, 170)
    bgra[int(0.74 * h) : int(0.78 * h), int(0.93 * w) : int(0.96 * w), :3] = (180, 180, 180)

    obs = build_atlas_observation_from_frame(bgra, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs.atlas_ui_open is True
    assert obs.atlas_node_selected is False
    assert obs.waystone_inserted is False
    assert obs.inventory_open is False
    assert obs.candidates == ()


def test_blue_pin_saturation_excludes_snow_mountain():
    import numpy as np
    from play_runtime.vision_atlas_mapping import build_atlas_observation_from_frame, load_atlas_ui_anchors

    anc = load_atlas_ui_anchors()
    h, w = 576, 960
    bgra = np.full((h, w, 4), (25, 22, 12, 255), dtype=np.uint8)
    y0, y1 = int(0.012 * h), int(0.044 * h)
    bgra[y0:y1, int(0.43 * w) : int(0.57 * w), :3] = (75, 115, 145)
    bgra[y0 + 2 : y1 - 2, int(0.44 * w) : int(0.56 * w) : 3, :3] = (180, 215, 240)
    bgra[int(0.015 * h) : int(0.038 * h), int(0.618 * w) : int(0.635 * w), :3] = (15, 20, 40)
    bgra[int(0.019 * h) : int(0.034 * h), int(0.622 * w) : int(0.631 * w), :3] = (30, 50, 210)

    sx, sy = int(0.55 * w), int(0.36 * h)
    bgra[sy - 6 : sy + 6, sx - 6 : sx + 6, :3] = (199, 180, 163)
    px, py = int(0.43 * w), int(0.33 * h)
    bgra[py - 5 : py + 5, px - 5 : px + 5, :3] = (165, 120, 88)

    obs = build_atlas_observation_from_frame(bgra, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs.atlas_ui_open is True
    assert len(obs.atlas_nodes) == 1
    assert abs(obs.atlas_nodes[0].x - 0.43) < 0.02 and abs(obs.atlas_nodes[0].y - 0.33) < 0.02


def test_terrain_bright_primary_patch_alone_does_not_mean_a_filled_socket():
    import numpy as np
    from play_runtime.vision_atlas_mapping import _evaluate_node_panel_at_offset
    rng = np.random.default_rng(525)
    for h, w in ((576, 960), (1080, 1920)):
        frame = np.zeros((h, w, 3), np.uint8)
        frame[int(.67*h):int(.72*h),int(.40*w):int(.47*w)] = (40, 110, 180)
        slots = frame[int(.52*h):int(.64*h),int(.4*w):int(.464*w)]
        slots[:] = rng.integers(45, 180, slots.shape, dtype=np.uint8)
        def inspect():
            return _evaluate_node_panel_at_offset(frame, h, w, ax0=.402, ay0=.678, ax1=.462, ay1=.712,
                acx=.432, acy=.695, wx0=.400, wy0=.52, wx1=.464, wy1=.64, dy=0., require_card_backdrop=False)
        assert inspect() is None
        slots[len(slots)//2:] = 10
        slots[:,slots.shape[1]//2:] = 10
        assert inspect()["waystone_inserted"]
        slots[:] = 9
        assert not inspect()["waystone_inserted"]


def test_dynamic_node_panel_detects_upper_daegwangjang_lower_rocky_and_rejects_empty_atlas():
    import numpy as np
    from play_runtime.vision_atlas_mapping import _to_client_y, build_atlas_observation_from_frame, load_atlas_ui_anchors

    anc = load_atlas_ui_anchors()
    h, w = 576, 960

    def _base_client_atlas_frame():
        bgra = np.full((h, w, 4), (42, 36, 18, 255), dtype=np.uint8)
        y0, y1 = int(0.012 * h), int(0.044 * h)
        bgra[y0:y1, int(0.43 * w) : int(0.57 * w), :3] = (75, 115, 145)
        bgra[y0 + 2 : y1 - 2, int(0.44 * w) : int(0.56 * w) : 3, :3] = (180, 215, 240)
        bgra[int(0.015 * h) : int(0.038 * h), int(0.618 * w) : int(0.635 * w), :3] = (15, 20, 40)
        bgra[int(0.019 * h) : int(0.034 * h), int(0.622 * w) : int(0.631 * w), :3] = (30, 50, 210)
        return bgra

    f_upper = _base_client_atlas_frame()
    dy = -0.072
    wy0, wy1 = _to_client_y(0.520) + dy, _to_client_y(0.638) + dy
    ay0, ay1 = _to_client_y(0.678) + dy, _to_client_y(0.712) + dy
    f_upper[int(wy0 * h) : int(wy1 * h), int(0.325 * w) : int(0.538 * w), :3] = (16, 16, 16)
    f_upper[int((wy0 + 0.01) * h) : int((wy0 + 0.05) * h), int(0.402 * w) : int(0.428 * w), :3] = (85, 125, 175)
    f_upper[int((wy0 + 0.015) * h) : int((wy0 + 0.045) * h) : 2, int(0.405 * w) : int(0.425 * w) : 2, :3] = (15, 20, 25)
    f_upper[int(ay0 * h) : int(ay1 * h), int(0.402 * w) : int(0.462 * w), :3] = (45, 115, 165)

    obs_up = build_atlas_observation_from_frame(f_upper, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc, now=3.0)
    assert obs_up.atlas_ui_open is True
    assert obs_up.atlas_node_selected is True
    assert obs_up.waystone_inserted is True
    assert obs_up.activate_button_enabled is True
    assert obs_up.activate_button_point is not None
    assert abs(obs_up.activate_button_point[1] - (_to_client_y(0.695) + dy)) < 0.015
    assert obs_up.waystone_slot_point is not None and abs(obs_up.waystone_slot_point[1] - (_to_client_y(0.549) + dy)) < 0.015
    assert obs_up.node_panel_close_point is not None and abs(obs_up.node_panel_close_point[1] - (_to_client_y(0.373) + dy)) < 0.015

    occluded = f_upper.copy()
    occluded[int(.40*h):int(.86*h), :int(.40*w), :3] = 0
    unknown = build_atlas_observation_from_frame(occluded, zone_kind="hideout", anchors=anc)
    assert not unknown.inventory_open
    assert not unknown.atlas_node_selected
    assert not unknown.waystone_inserted

    f_low = _base_client_atlas_frame()
    lwy0, lwy1 = _to_client_y(0.520), _to_client_y(0.638)
    lay0, lay1 = _to_client_y(0.678), _to_client_y(0.712)
    f_low[int(lwy0 * h) : int(lwy1 * h), int(0.325 * w) : int(0.538 * w), :3] = (14, 14, 14)
    f_low[int(lwy0 * h) : int((lwy0 + 0.055) * h), int(0.399 * w) : int(0.432 * w), :3] = (8, 8, 8)
    f_low[int(lay0 * h) : int(lay1 * h), int(0.402 * w) : int(0.462 * w), :3] = (40, 40, 40)
    f_low[int((lay0 + 0.008) * h) : int((lay1 - 0.008) * h) : 2, int(0.415 * w) : int(0.450 * w) : 2, :3] = (165, 165, 165)

    obs_low = build_atlas_observation_from_frame(f_low, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs_low.atlas_ui_open is True
    assert obs_low.atlas_node_selected is True
    assert obs_low.waystone_inserted is False
    assert obs_low.activate_button_enabled is False

    f_empty = _base_client_atlas_frame()
    f_empty[int(0.40 * h) : int(0.72 * h), int(0.35 * w) : int(0.52 * w), :3] = (70, 62, 35)
    f_empty[int(0.61 * h) : int(0.64 * h), int(0.41 * w) : int(0.45 * w) : 2, :3] = (150, 140, 120)
    obs_em = build_atlas_observation_from_frame(f_empty, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs_em.atlas_ui_open is True
    assert obs_em.atlas_node_selected is False
    assert obs_em.waystone_inserted is False

    terrain = _base_client_atlas_frame()
    terrain[int(.30*h):int(.88*h),int(.27*w):int(.61*w),:3]=(14,14,14)
    terrain[int(lay0*h):int(lay1*h):2,int(.412*w):int(.451*w):3,:3]=(94,140,200)
    unselected=build_atlas_observation_from_frame(terrain,zone_kind="hideout",anchors=anc)
    assert unselected.atlas_ui_open and not unselected.atlas_node_selected
    assert not unselected.waystone_inserted and unselected.activate_button_point is None


def test_is_active_ingame_hud_tolerates_bottom_strip_crop_drift_when_globes_and_skills_strong():
    import numpy as np
    from play_runtime import vision_io_core as bot

    h, w = 576, 960
    frame = np.full((h, w, 3), 18, dtype=np.uint8)
    bottom = frame[int(h * 0.795):, :]

    left_side = bottom[:, :int(w * 0.13)]
    left_side[:, ::2] = (20, 20, 180)
    left_side[:, 1::2] = (10, 10, 90)
    left_side[int(h * 0.06):int(h * 0.158), int(w * 0.035):int(w * 0.095)] = (20, 20, 210)

    right_side = bottom[:, int(w * 0.87):]
    right_side[:, ::2] = (220, 110, 20)
    right_side[:, 1::2] = (40, 15, 10)
    right_side[int(h * 0.06):int(h * 0.158), int(w * 0.035):int(w * 0.095)] = (210, 40, 20)

    skills = bottom[int(h * 0.08):int(h * 0.18), int(w * 0.735):int(w * 0.865)]
    skills[::2, :] = (160, 140, 120)
    skills[1::2, :] = (30, 30, 30)

    wide_strip = bottom[-max(10, int(h * 0.060)):, int(w * 0.32):int(w * 0.68)]
    half_w = int(wide_strip.shape[1] * 0.55)
    wide_strip[2:6, :half_w] = (95, 95, 95)
    wide_strip[6:10, :half_w] = (25, 25, 25)

    assert bot.is_active_ingame_hud_bgr(frame) is True
    assert bot.is_active_ingame_hud_bgr(np.zeros((h, w, 3), dtype=np.uint8)) is False
    assert bot.is_active_ingame_hud_bgr(np.full((h, w, 3), 90, dtype=np.uint8)) is False
    no_globes = frame.copy()
    no_globes[int(h * 0.795):, :int(w * 0.13)] = 18
    assert bot.is_active_ingame_hud_bgr(no_globes) is False


def test_should_reset_capture_source_never_tears_down_on_unsafe_screen():
    from play_runtime.vision_session import _should_reset_capture_source

    assert _should_reset_capture_source("unsafe_screen", 1, needs_restart=False) is False
    assert _should_reset_capture_source("unsafe_screen", 6, needs_restart=False) is False
    assert _should_reset_capture_source("unsafe_screen", 52, needs_restart=False) is False
    assert _should_reset_capture_source("capture_no_frame", 1, needs_restart=False) is False
    assert _should_reset_capture_source("capture_no_frame", 2, needs_restart=False) is False
    assert _should_reset_capture_source("capture_no_frame", 3, needs_restart=False) is True
    assert _should_reset_capture_source("capture_native_fatal", 1, needs_restart=False) is True
    assert _should_reset_capture_source("unsafe_screen", 1, needs_restart=True) is True


def test_hud_stays_true_when_mana_depleted_in_combat_and_returns_diag_metrics():
    import numpy as np
    from play_runtime import vision_io_core as bot

    h, w = 576, 960
    frame = np.full((h, w, 3), 18, dtype=np.uint8)
    bottom = frame[int(h * 0.795):, :]
    left_side = bottom[:, :int(w * 0.13)]
    left_side[:, ::2] = (20, 20, 180)
    left_side[:, 1::2] = (10, 10, 90)
    left_side[int(h * 0.06):int(h * 0.158), int(w * 0.035):int(w * 0.095)] = (20, 20, 210)
    right_side = bottom[:, int(w * 0.87):]
    right_side[:, ::2] = (120, 120, 120)
    right_side[:, 1::2] = (30, 30, 30)
    right_side[int(h * 0.06):int(h * 0.158), int(w * 0.035):int(w * 0.095)] = (25, 25, 25)
    skills = bottom[int(h * 0.08):int(h * 0.18), int(w * 0.735):int(w * 0.865)]
    skills[::2, :] = (160, 140, 120)
    skills[1::2, :] = (30, 30, 30)
    strip = bottom[-max(6, int(h * 0.035)):, int(w * 0.32):int(w * 0.68)]
    strip[1:4, :] = (110, 110, 110)
    strip[4:, :] = (25, 25, 25)

    diag_info = bot.diagnose_ingame_hud_bgr(frame)
    assert diag_info["hud"] is True
    assert diag_info["r_dom"] == 0.0
    assert diag_info["l_dom"] >= 0.90
    assert bot.is_active_ingame_hud_bgr(frame) is True


def test_hud_passes_real_plaza_measured_margins_and_blocks_loading_or_dark_death():
    import numpy as np
    from play_runtime import vision_io_core as bot

    h, w = 576, 960
    frame = np.full((h, w, 3), 18, dtype=np.uint8)
    bottom = frame[int(h * 0.795):, :]

    left_side = bottom[:, :int(w * 0.13)]
    left_side[int(h * 0.06):int(h * 0.158), int(w * 0.035):int(w * 0.095)] = (15, 15, 210)
    left_side[:, 4:7] = (140, 140, 140)
    left_side[:, 7:10] = (20, 20, 20)
    left_side[:, 10:13] = (140, 140, 140)
    left_side[:, 13:16] = (20, 20, 20)
    left_side[:, 16:19] = (140, 140, 140)

    right_side = bottom[:, int(w * 0.87):]
    right_side[int(h * 0.06):int(h * 0.158), int(w * 0.035):int(w * 0.095)] = (210, 40, 15)
    right_side[:, 4:7] = (140, 140, 140)
    right_side[:, 7:10] = (20, 20, 20)
    right_side[:, 10:13] = (140, 140, 140)
    right_side[:, 13:16] = (20, 20, 20)
    right_side[:, 16:19] = (140, 140, 140)

    skills = bottom[int(h * 0.08):int(h * 0.18), int(w * 0.735):int(w * 0.865)]
    skills[::8, :] = (160, 140, 120)
    skills[1::8, :] = (25, 25, 25)

    wide_strip = bottom[-max(10, int(h * 0.060)):, int(w * 0.32):int(w * 0.68)]
    w90 = int(wide_strip.shape[1] * 0.90)
    wide_strip[2:6, :w90] = (100, 100, 100)
    wide_strip[6:10, :w90] = (25, 25, 25)
    strip = bottom[-max(6, int(h * 0.035)):, int(w * 0.32):int(w * 0.68)]
    s60 = int(strip.shape[1] * 0.60)
    strip[2:6, :s60] = (105, 105, 105)
    strip[6:10, :s60] = (20, 20, 20)

    d = bot.diagnose_ingame_hud_bgr(frame)
    assert d["hud"] is True, f"Expected HUD=True for live Plaza margins, got {d}"
    assert 0.04 <= d["l_fr"] <= 0.08
    assert 0.55 <= d["s_span"] <= 0.65

    assert bot.is_active_ingame_hud_bgr(np.zeros((h, w, 3), dtype=np.uint8)) is False
    assert bot.is_active_ingame_hud_bgr(np.full((h, w, 3), 85, dtype=np.uint8)) is False
    dark_death = frame.copy()
    dark_death[int(h * 0.795):, :int(w * 0.13)] = 15
    dark_death[int(h * 0.795):, int(w * 0.87):] = 15
    assert bot.is_active_ingame_hud_bgr(dark_death) is False


def test_score_hub_static_frozen_screen_recovers_only_for_verified_score_hub_panels(tmp_path):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from types import SimpleNamespace
    from play_runtime import vision_session
    from play_runtime.vision_liveness import LivenessState
    from play_runtime.vision_score_run import ScoreRun

    font = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 22)
    inv_font = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 26)

    def put_korean(bgr, xy, text, color=(245, 228, 185), *, use_font=font):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        ImageDraw.Draw(pil).text(xy, text, font=use_font, fill=color)
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    def paint_red_x(bgr, cx, cy):
        bgr[cy - 7:cy + 8, cx - 7:cx + 8] = (18, 18, 28)
        for d in range(-4, 5):
            for ox in (-1, 0, 1):
                bgr[cy + d, cx + d + ox] = (30, 42, 225)
                bgr[cy + d, cx - d + ox] = (30, 42, 225)

    def make_top_chrome_panel(title_text="", *, covered_atlas=False):
        raw = np.full((1351, 2560, 3), 26, dtype=np.uint8)
        raw[16:61, 1080:1462] = (52, 118, 158)
        raw[16:61, 1080:1091] = (88, 195, 245)
        raw[16:61, 1445:1462] = (88, 195, 245)
        raw[68:110, 920:1640] = (35, 55, 75)
        raw[68:110, 920:985] = (70, 150, 195)
        raw[220:1020, 370:1620] = 48
        if covered_atlas:
            raw = put_korean(raw, (1215, 23), "아틀라")
            raw[14:350, 1300:1820] = 14
            frame = cv2.resize(raw, (960, 576), interpolation=cv2.INTER_AREA)
            return frame, raw
        if title_text:
            raw = put_korean(raw, (1218, 23), title_text)
        frame = cv2.resize(raw, (960, 576), interpolation=cv2.INTER_AREA)
        paint_red_x(frame, 603, 16)
        return frame, raw

    def make_inventory_panel():
        raw = np.full((1351, 2560, 3), 24, dtype=np.uint8)
        raw[56:108, 1968:2310] = (42, 72, 98)
        raw[56:108, 1968:2025] = (82, 185, 235)
        raw[56:108, 2275:2310] = (82, 185, 235)
        raw = put_korean(raw, (2068, 66), "소지품창", color=(242, 222, 175), use_font=inv_font)
        frame = cv2.resize(raw, (960, 576), interpolation=cv2.INTER_AREA)
        paint_red_x(frame, 941, 36)
        return frame, raw

    snap_frozen = SimpleNamespace(
        state=LivenessState.FROZEN_SCREEN,
        reason_code="frozen_world",
        safe_for_window_calls=True,
    )
    snap_hung = SimpleNamespace(
        state=LivenessState.FROZEN_SCREEN,
        reason_code="game_hung",
        safe_for_window_calls=False,
    )

    run = ScoreRun(tmp_path, SimpleNamespace(), "static_hub_guard")
    try:
        run.book.private_hub = "HideoutShrine:1"
        sentinel_frame = np.full((576, 960, 3), 7, dtype=np.uint8)
        run.reader.bind(sentinel_frame, sentinel_frame, 12.5)
        run.reader.missing_mark = True
        previous_stock = ("HideoutShrine:1", 9.0, 3, 1, 2)
        run._stash_stock = previous_stock
        run._need_waystone_supply = True
        original_progress = dict(vars(run.book))

        atlas_pair = make_top_chrome_panel("세계")
        tree_pair = make_top_chrome_panel("아틀라스 스킬")
        waypoint_pair = make_top_chrome_panel("순간이동")
        covered_tree_pair = make_top_chrome_panel(covered_atlas=True)
        stash_pair = make_inventory_panel()
        floor_frame = np.full((576, 960, 3), 32, dtype=np.uint8)

        for frame_img, raw_img in (atlas_pair, tree_pair, covered_tree_pair, stash_pair):
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=frame_img,
                zone="HideoutShrine:1", now=20.0, raw=raw_img,
            ) is True

        for hub_kind, zone_id in (("hideout", "HideoutShrine:1"), ("hideout", "HideoutOther:9"), ("town", "TownAct3:1")):
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind=hub_kind, frame=waypoint_pair[0],
                zone=zone_id, now=20.0, raw=waypoint_pair[1],
            ) is True

        for blocked_title in ("패시브 스킬", "매시보 스킬", "대시니 스길", "패시브 스킬 반환", "설정", ""):
            b_frame, b_raw = make_top_chrome_panel(blocked_title)
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=b_frame,
                zone="HideoutShrine:1", now=20.0, raw=b_raw,
            ) is False
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="town", frame=b_frame,
                zone="TownAct3:1", now=20.0, raw=b_raw,
            ) is False

        assert vision_session._should_allow_score_hub_static_frozen_screen(
            snap_frozen, score_run=run, zone_kind="hideout", frame=floor_frame,
            zone="HideoutShrine:1", now=20.0, raw=floor_frame,
        ) is False
        for f_frame, f_raw in (atlas_pair, tree_pair, covered_tree_pair, stash_pair):
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=f_frame,
                zone="HideoutOther:9", now=20.0, raw=f_raw,
            ) is False
        for non_hub in ("field", "combat", "unknown", ""):
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind=non_hub, frame=atlas_pair[0],
                zone="HideoutShrine:1", now=20.0, raw=atlas_pair[1],
            ) is False
        assert vision_session._should_allow_score_hub_static_frozen_screen(
            snap_frozen, score_run=None, zone_kind="hideout", frame=atlas_pair[0],
            zone="HideoutShrine:1", now=20.0, raw=atlas_pair[1],
        ) is False
        assert vision_session._should_allow_score_hub_static_frozen_screen(
            snap_hung, score_run=run, zone_kind="hideout", frame=atlas_pair[0],
            zone="HideoutShrine:1", now=20.0, raw=atlas_pair[1],
        ) is False

        assert run.reader.frame is sentinel_frame
        assert run.reader.original is sentinel_frame
        assert run.reader.captured == 12.5
        assert run.reader.missing_mark is True
        assert not hasattr(run, "supply") and not hasattr(run, "atlas_progress")
        assert run._stash_stock is previous_stock
        assert run._need_waystone_supply is True
        assert vars(run.book) == original_progress
        assert run.book.private_hub == "HideoutShrine:1"

        from play_runtime import vision_waystone_supply as supply_mod
        orig_combined = supply_mod._combined_shop
        orig_dialog = supply_mod._dialog_rows
        try:
            supply_mod._combined_shop = lambda *_a, **_k: True
            supply_mod._dialog_rows = lambda *_a, **_k: ()
            run.book.supplied = False
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=floor_frame,
                zone="HideoutShrine:1", now=20.0, raw=floor_frame,
            ) is True
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=floor_frame,
                zone="HideoutOther:9", now=20.0, raw=floor_frame,
            ) is False
            run.book.supplied = True
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=floor_frame,
                zone="HideoutShrine:1", now=20.0, raw=floor_frame,
            ) is False

            supply_mod._combined_shop = lambda *_a, **_k: False
            supply_mod._dialog_rows = lambda *_a, **_k: [dict(text="도리아니", x=10, y=10, w=30, h=10)]
            run.book.supplied = False
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=floor_frame,
                zone="HideoutShrine:1", now=20.0, raw=floor_frame,
            ) is True
            run.book.supplied = True
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=floor_frame,
                zone="HideoutShrine:1", now=20.0, raw=floor_frame,
            ) is False
        finally:
            supply_mod._combined_shop = orig_combined
            supply_mod._dialog_rows = orig_dialog
    finally:
        run.close()


def test_v11499_disabled_gray_card_over_green_forest_and_red_lock_never_false_occupied_or_activate(monkeypatch):
    import numpy as np
    from play_runtime.vision_atlas_mapping import _to_client_y, build_atlas_observation_from_frame, load_atlas_ui_anchors
    from play_runtime.vision_score_scene import Reader, _TRAVEL, activation_point

    anc = load_atlas_ui_anchors()
    h, w = 576, 960
    bgra = np.full((h, w, 4), (45, 58, 58, 255), dtype=np.uint8)
    y0, y1 = int(0.012 * h), int(0.044 * h)
    bgra[y0:y1, int(0.43 * w) : int(0.57 * w), :3] = (75, 115, 145)
    bgra[y0 + 2 : y1 - 2, int(0.44 * w) : int(0.56 * w) : 3, :3] = (180, 215, 240)
    bgra[int(0.015 * h) : int(0.038 * h), int(0.618 * w) : int(0.635 * w), :3] = (15, 20, 40)
    bgra[int(0.019 * h) : int(0.034 * h), int(0.622 * w) : int(0.631 * w), :3] = (30, 50, 210)

    dy = -0.048
    wy0, wy1 = _to_client_y(0.520) + dy, _to_client_y(0.638) + dy
    ay0, ay1 = _to_client_y(0.678) + dy, _to_client_y(0.712) + dy
    bgra[int((wy0 - 0.02) * h) : int((ay1 + 0.01) * h), int(0.325 * w) : int(0.538 * w), :3] = (14, 14, 14)
    bgra[int(wy0 * h) : int((wy0 + 0.058) * h), int(0.399 * w) : int(0.465 * w), :3] = (8, 8, 8)
    lock_y0 = int((wy0 + 0.068) * h)
    lock_y1 = int((wy0 + 0.115) * h)
    bgra[lock_y0:lock_y1, int(0.399 * w) : int(0.465 * w), :3] = (28, 29, 49)
    bgra[lock_y0 + 4 : lock_y1 - 4 : 2, int(0.405 * w) : int(0.455 * w) : 2, :3] = (22, 24, 155)
    bgra[int(ay0 * h) : int(ay1 * h), int(0.402 * w) : int(0.462 * w), :3] = (38, 39, 39)
    bgra[int((ay0 + 0.006) * h) : int((ay1 - 0.006) * h) : 2, int(0.415 * w) : int(0.450 * w) : 2, :3] = (178, 178, 178)

    bgra[int((ay1 + 0.012) * h) : int((ay1 + 0.085) * h), int(0.395 * w) : int(0.470 * w), :3] = (55, 82, 81)
    bgra[int((ay1 + 0.018) * h) : int((ay1 + 0.075) * h) : 2, int(0.402 * w) : int(0.462 * w) : 2, :3] = (82, 118, 116)

    obs = build_atlas_observation_from_frame(bgra, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs.atlas_node_selected is True
    assert obs.waystone_inserted is False
    assert obs.activate_button_enabled is False
    assert obs.activate_button_point is None

    ap_frame = np.zeros((576, 960, 3), np.uint8)
    bx, by = 415, 402
    ap_frame[by - 10 : by + 10, bx - 24 : bx + 24] = (45, 58, 58)
    ap_frame[by - 6 : by + 6, bx - 9 : bx + 9][_TRAVEL > 0] = (140, 175, 175)
    assert activation_point(ap_frame, (398, by - 97)) is None

    rd = Reader()
    try:
        monkeypatch.setattr(rd, "region", lambda *_a, **_k: [])
        obs_fallback = type(obs)(
            zone_kind="hideout",
            atlas_ui_open=True,
            atlas_node_selected=True,
            waystone_inserted=True,
            waystone_slot_point=(398 / 960.0, (by - 97) / 576.0),
            activate_button_point=(bx / 960.0, by / 576.0),
            activate_button_enabled=True,
        )
        sc = rd.atlas(ap_frame, obs_fallback, None)
        assert all(t.name != "activate" for t in sc.targets)
    finally:
        rd.close()
