import queue
import threading
from unittest.mock import Mock

from play_runtime import live


def test_offline_loop_no_key_no_connection(tmp_path,monkeypatch):
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    monkeypatch.setattr(live,"log_event",Mock())
    client.frame=Mock(return_value="image")
    client.computer.inspect=Mock(side_effect=lambda image:client.stop.set())
    client.run_local()
    client.computer.inspect.assert_called_once_with("image")
    assert not client.connected


def test_local_loot_excludes_magic_flasks_and_unknown():
    assert live.category("파랑 마법 장비 주의","장갑") is None
    assert live.category("노랑 희귀 장비","생명력 플라스크") is None
    assert live.category("노랑 희귀 장비","") is None
    assert live.category("노랑 희귀 장비","희귀 장화")=="rare"
    assert live.category("흰색","미가공 스킬 젬")=="gem"
    assert live.category("흰색","엑잘티드 오브")=="currency"
    assert live.category("주황","거점") is None


def test_pending_purchase_freezes_all_input(tmp_path):
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    (tmp_path/"boot_order.json").write_text('{"stage":"buy_sent"}')
    client.computer.inspect=Mock()
    client.tick("frame")
    assert client.computer.manual
    client.computer.inspect.assert_not_called()


def test_no_active_google_api_endpoints():
    from pathlib import Path
    root=Path(__file__).parent
    for src in [*root.glob("*.py"),*(root/"play_runtime").glob("*.py")]:
        if src.name.startswith("test"):
            continue
        code=src.read_text(encoding="utf8")
        for forbidden in ("generativelanguage.googleapis.com","aiplatform.googleapis.com","GEMINI_API_KEY","google.genai","api.typesafe.ai","websocket.create_connection"):
            assert forbidden not in code,src


def test_local_vendor_requires_verified_review_and_protects_registered_items(tmp_path,monkeypatch):
    from types import SimpleNamespace
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    app=client.computer
    app.ready=Mock(return_value=True)
    app.storage_step=Mock()
    app.next_service=float("inf")
    app.storage="review"
    app.candidate=((2,3),"item")
    app.service_cards={"selling":("sell",(2,3)),"keeping":("keep",(2,3))}
    client.protected_names={"보호 장비"}
    for name,action,expected in [("보호 장비","review","keeping"),("화폐","stash","keeping"),("낡은 검","review","selling")]:
        monkeypatch.setattr(live.inventory,"classify",lambda *args:SimpleNamespace(name=name,action=action))
        client.local_storage(app)
        app.storage_step.assert_called_once_with(expected)
        app.storage_step.reset_mock()
    client.stop.set()
    client.local_storage(app)
    app.storage_step.assert_not_called()


def test_local_classification_sends_verified_currency_to_its_tab(tmp_path,monkeypatch):
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    app=client.computer
    app.ready=Mock(return_value=True)
    app.route_items=Mock()
    app.storage="deposit"
    app.next_service=float("inf")
    app.service_cards={"card":("classify",(1,2))}
    app.service_image=object()
    monkeypatch.setattr(app,"local_tab",lambda frame,point:"화폐")
    client.local_storage(app)
    app.route_items.assert_called_once_with(["card"],"화폐")


def test_local_command_does_not_start_network_or_execute_arbitrary_input(tmp_path):
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    client.computer.inspect=Mock(return_value=None)
    client.computer.start_stash=Mock()
    client.messages.put((None,"구매"))
    client.tick("sample")
    client.computer.start_stash.assert_not_called()
    assert not hasattr(client,"session")
    assert not hasattr(live,"websocket")


def test_local_direction_uses_tab_path(monkeypatch):
    import numpy as np
    from ai_direction_guide import AiDirectionEngine
    from play_runtime import poe2_local_reflex_bot as bot
    monkeypatch.setattr(bot,"choose_bfs_frontier_direction_from_map_bgr",lambda *a,**k:(2,"E",1,0,{"renderInfo":{"usedTabRidge":True}}))
    seen=[]
    engine=AiDirectionEngine(enabled=True,on_result=seen.append)
    assert engine.request_judge(np.zeros((576,960,3),np.uint8))
    assert engine.wait_until_idle()
    assert seen[0].direction=="E" and seen[0].provider=="local"


def test_local_tooltip_does_not_guess_unknown_or_mixed_classes():
    classify=lambda *names: live.inventory.tooltip_tab([{"text":name} for name in names])
    assert classify("엑잘티드 오브")=="화폐"
    assert classify("미가공 스킬 젬")=="스킬"
    assert classify("장갑")=="창고"
    assert classify("장갑","퀘스트 아이템") is None
    assert classify("장갑","엑잘티드 오브") is None
    assert classify("모르는 물건") is None


def test_paid_review_requires_local_choice_and_never_submits_new_purchase(tmp_path,monkeypatch):
    import json
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    (tmp_path/"boot_order.json").write_text(json.dumps(dict(id="receipt",stage="buy_sent")))
    client.computer.manual=True
    client.computer.ready=Mock(return_value=True)
    client.order.resume_paid=Mock(return_value=False)
    client.order.step=Mock()
    client.tick("image")
    client.order.resume_paid.assert_not_called()
    client.messages.put((None,"구매 장화 장착"))
    client.tick("image")
    client.order.resume_paid.assert_called_once_with(client.computer,"receipt")
    client.order.step.assert_not_called()
    assert client.computer.manual


def test_local_chat_no_api_key_prompt(tmp_path):
    from PySide6 import QtWidgets
    from local_play import PlayChat
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tab=PlayChat(tmp_path)
    assert tab.equip_paid.isHidden()
    (tmp_path/"boot_order.json").write_text('{"stage":"buy_sent"}')
    tab.refresh()
    assert not tab.equip_paid.isHidden() and not tab.equip_paid.isEnabled()
    assert "Gemini" not in tab.log.toPlainText()
    tab.close()


def test_local_loot_yields_to_combat(tmp_path):
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    client.computer.cards={"id":(10,10,20,10)}
    client.local_loot=Mock()
    (tmp_path/"reflex_bot_status.json").write_text('{"mode":"COMBAT","detectedMonsters":1}')
    client.tick("image")
    assert not client.computer.cards
    client.local_loot.assert_not_called()


def test_protected_order_waits_for_explicit_review_before_focus(tmp_path):
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    client.computer.manual=True
    assert not client.focus_allowed()
    client.request_paid_review()
    assert client.focus_allowed()
    client.stop.set()
    assert not client.focus_allowed()
    client.stop.clear()
    client.review_requested=False
    client.computer.manual=False
    assert client.focus_allowed()


def _make_boss_test_frame(
    bar_w: int = 206,
    mob_xy: tuple[int, int] | None = None,
    boss_xy: tuple[int, int] | None = None,
    shift: tuple[int, int] = (0, 0),
):
    import cv2
    import numpy as np

    rng = np.random.default_rng(7)
    tile = rng.integers(45, 95, (576, 960), np.uint8)
    tile = cv2.GaussianBlur(tile, (5, 5), 1.2)
    sx, sy = shift
    if sx or sy:
        tile = np.roll(np.roll(tile, sy, axis=0), sx, axis=1)
    frame = np.stack([tile, tile, tile], axis=2)
    if bar_w > 0:
        frame[29:41, 293:293 + bar_w] = (20, 22, 180)
    if mob_xy is not None:
        mx, my = mob_xy
        frame[my - 4:my + 4, mx - 18:mx + 18] = (70, 70, 70)
        frame[my - 2:my + 2, mx - 15:mx + 15] = (24, 27, 155)
    if boss_xy is not None:
        bx, by = boss_xy
        body_rng = np.random.default_rng(101)
        patch = cv2.GaussianBlur(body_rng.integers(95, 164, (140, 110, 3), np.uint8), (5, 5), 1.0)
        frame[by - 70:by + 70, bx - 55:bx + 55] = patch
    return frame


def test_boss_frozen_keeps_recent_target_and_compensates_camera_shift(tmp_path, monkeypatch):
    import cv2
    from types import SimpleNamespace
    from unittest.mock import Mock
    from play_runtime import poe2_local_reflex_bot as bot

    for key in ("STOP_FLAG", "PAUSE_FLAG", "STREAM_STATUS_FILE", "DEBUG_BOXES_FILE"):
        monkeypatch.setattr(bot, key, tmp_path / key)

    vision = bot.ReflexVision()
    goal = {"currentZone": "모래에 휩쓸린 습지", "zoneChanged": False}
    try:
        # 4 frames with moving boss body (no overhead hp_bar) so MonsterTracker confirms kind='motion'.
        for i, bx in enumerate((560, 572, 584, 596)):
            f = _make_boss_test_frame(bar_w=206, boss_xy=(bx, 240))
            a1 = vision.analyze(f, cv2.cvtColor(f, cv2.COLOR_BGR2HSV), goal, 10.0 + i * 0.1, False, True, False)
        assert a1.boss is True and len(a1.boxes) == 1 and a1.boxes[0]["kind"] == "motion"
        orig_x, orig_y = a1.boxes[0]["aimX"], a1.boxes[0]["aimY"]

        # Boss freezes (0 pixel motion) while camera shifts (+24, -12).
        frame2 = _make_boss_test_frame(bar_w=206, boss_xy=None, shift=(24, -12))
        hsv2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2HSV)
        a2 = vision.analyze(frame2, hsv2, goal, 11.5, False, True, False)
        assert a2.boss is True and len(a2.boxes) == 1
        hold_box = a2.boxes[0]
        assert hold_box["kind"] == "boss_hold"
        assert bot.select_attack_box(a2.boxes) == hold_box
        assert abs(hold_box["aimX"] - (orig_x + 24)) <= 4
        assert abs(hold_box["aimY"] - (orig_y - 12)) <= 4

        # send_frame_input accepts boss_hold target while top boss bar remains active.
        shot = dict(ok=True, imageWidth=960, imageHeight=576, cropWidth=960, cropHeight=576)
        aim = (hold_box["aimX"], hold_box["aimY"])
        ts = 11.5
        bot.write_json_safe(
            bot.DEBUG_BOXES_FILE,
            dict(
                ts=ts,
                mode="COMBAT",
                boxes=[bot.img_box_to_screen_box(hold_box, shot)],
                activeAim=dict(x=aim[0], y=aim[1], kind="boss_hold"),
            ),
        )
        monkeypatch.setattr(bot.time, "time", lambda: ts)
        monkeypatch.setattr(bot, "game_window_matches", lambda *a: True)
        monkeypatch.setattr(bot, "load_tools_state", lambda: dict(auto_attack=True))
        monkeypatch.setattr(bot, "check_all_modules_ready", lambda *a: (True, ""))
        monkeypatch.setattr(bot, "capture_game_frame", lambda **kw: (shot, frame2, hsv2, None))
        monkeypatch.setattr(bot, "_zones_for_frame", lambda *a: a2.zones)
        monkeypatch.setattr(bot, "detect_attack_cues", lambda *a: [])
        monkeypatch.setattr(bot, "predict_attacks", lambda *a: None)
        monkeypatch.setattr(bot, "aim_and_fire_target", lambda fn, x, y, **kw: fn("click", dict(x=x, y=y)))
        worker = Mock(return_value=dict(ok=True))
        monkeypatch.setattr(bot, "call_worker", worker)
        monkeypatch.setattr(bot, "log_event", Mock())

        reply = bot.send_frame_input(
            shot, frame2, aim, "RMB", hold_box, ts, goal, Mock(step=lambda f: goal),
            SimpleNamespace(danger=None, patterns=[]),
        )
        assert reply.get("ok") is True
        worker.assert_called_once_with("click", dict(x=aim[0], y=aim[1]))

        # Boss HP bar drops -> progress timer refreshes past initial 5s window.
        frame3 = _make_boss_test_frame(bar_w=165, boss_xy=None, shift=(24, -12))
        a3 = vision.analyze(frame3, cv2.cvtColor(frame3, cv2.COLOR_BGR2HSV), goal, 14.0, False, True, False)
        assert len(a3.boxes) == 1 and a3.boxes[0]["kind"] == "boss_hold"

        frame4 = _make_boss_test_frame(bar_w=165, boss_xy=None, shift=(24, -12))
        a4 = vision.analyze(frame4, cv2.cvtColor(frame4, cv2.COLOR_BGR2HSV), goal, 17.0, False, True, False)
        assert len(a4.boxes) == 1 and a4.boxes[0]["kind"] == "boss_hold"

        # Boss dies (top bar disappears) -> boss_hold clears immediately.
        frame5 = _make_boss_test_frame(bar_w=0, boss_xy=None, shift=(24, -12))
        a5 = vision.analyze(frame5, cv2.cvtColor(frame5, cv2.COLOR_BGR2HSV), goal, 17.5, False, True, False)
        assert a5.boss is False and a5.boxes == []
    finally:
        vision.close()


def test_boss_hold_times_out_when_boss_hp_unchanged_to_prevent_air_shooting():
    import cv2
    from play_runtime import poe2_local_reflex_bot as bot

    vision = bot.ReflexVision()
    goal = {"currentZone": "모래에 휩쓸린 습지", "zoneChanged": False}
    try:
        for i, bx in enumerate((560, 572, 584, 596)):
            f = _make_boss_test_frame(bar_w=206, boss_xy=(bx, 240))
            a1 = vision.analyze(f, cv2.cvtColor(f, cv2.COLOR_BGR2HSV), goal, 20.0 + i * 0.1, False, True, False)
        assert len(a1.boxes) == 1 and a1.boxes[0]["kind"] == "motion"

        # Boss disappears without taking damage: holds temporarily, then times out after 8s.
        empty_boss = _make_boss_test_frame(bar_w=206, boss_xy=None)
        hsv_empty = cv2.cvtColor(empty_boss, cv2.COLOR_BGR2HSV)
        a2 = vision.analyze(empty_boss, hsv_empty, goal, 22.0, False, True, False)
        assert len(a2.boxes) == 1 and a2.boxes[0]["kind"] == "boss_hold"

        a2_mid = vision.analyze(empty_boss, hsv_empty, goal, 26.0, False, True, False)
        assert len(a2_mid.boxes) == 1 and a2_mid.boxes[0]["kind"] == "boss_hold"

        a3 = vision.analyze(empty_boss, hsv_empty, goal, 28.5, False, True, False)
        assert a3.boxes == [] and bot.select_attack_box(a3.boxes) is None

        a4 = vision.analyze(empty_boss, hsv_empty, goal, 29.0, False, True, False)
        assert a4.boxes == []
    finally:
        vision.close()


def test_large_boss_motion_detection_and_local_boss_motion_seeding(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import cv2
    import numpy as np
    from play_runtime import boss_motion as bm
    from play_runtime import poe2_monster_detector as md

    monkeypatch.setattr(bm, "log_event", lambda *a, **k: None)

    rng = np.random.default_rng(31)
    bg = cv2.GaussianBlur(rng.integers(35, 95, (576, 960, 3), np.uint8), (5, 5), 1.0)
    # Large boss body (160x200 => ~5.8% of frame area, >3.5% default cap) with high-contrast texture (std > 12).
    body = cv2.GaussianBlur(rng.integers(105, 160, (200, 160, 3), np.uint8), (5, 5), 1.0)
    body[30:90, 40:120] = cv2.GaussianBlur(rng.integers(125, 162, (60, 80, 3), np.uint8), (3, 3), 0.7)
    body[110:170, 30:130] = cv2.GaussianBlur(rng.integers(95, 120, (60, 100, 3), np.uint8), (3, 3), 0.7)

    f0 = bg.copy()
    f0[140:340, 560:720] = body

    f1 = bg.copy()
    f1[140:340, 574:734] = body

    assert md.detect_monsters_residual_flow_bgr(f0, f1, boss_active=False) == []
    boss_boxes = md.detect_monsters_residual_flow_bgr(f0, f1, boss_active=True)
    assert len(boss_boxes) >= 1
    assert boss_boxes[0]["blobArea"] >= int(md.FLOW_WIDTH * md.FLOW_HEIGHT * 0.012)
    assert boss_boxes[0].get("largeBody") is True

    # Multi-limb diverging motion (lower coherence < 0.65) still passes under boss_active=True (0.55 * min_coherence).
    f1_limb = bg.copy()
    f1_limb[128:228, 572:732] = body[:100]
    f1_limb[252:352, 572:732] = body[100:]
    limb_boxes = md.detect_monsters_residual_flow_bgr(f0, f1_limb, boss_active=True)
    assert any(b.get("largeBody") for b in limb_boxes)

    # Pure local seeding in BossMotion.observe without boss_location.json.
    engine = bm.BossMotion(tmp_path)
    title = np.zeros((11, 352), np.uint8)
    title[:, 155:175] = 255
    bar = ("boss", 92, title, None)
    zones = SimpleNamespace(forbidden=np.zeros((576, 960), np.uint8))

    a1 = SimpleNamespace(boxes=[dict(boss_boxes[0])], danger=None, patterns=[], zones=zones)
    engine.observe(f1, bar, "모래에 휩쓸린 습지", 1.0, 0.95, a1)
    assert engine.template is not None and engine.template.shape == (64, 64)
    assert engine.name == "local_boss"
    assert not (tmp_path / "boss_location.json").exists()

    # Next matching frame confirms streak >= 2 and injects bossTitle target at boxes[0].
    a2 = SimpleNamespace(boxes=[], danger=None, patterns=[], zones=zones)
    engine.observe(f1, bar, "모래에 휩쓸린 습지", 1.15, 0.95, a2)
    assert a2.boxes and "bossTitle" in a2.boxes[0] and a2.boxes[0]["trackId"] == -1


def test_boss_hold_ignores_hp_bar_only_mobs_and_keeps_boss_targets():
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import poe2_local_reflex_bot as bot

    vision = bot.ReflexVision()
    zones = SimpleNamespace(waypoint_mask=np.zeros((576, 960), np.uint8))
    try:
        hp_mob = [{"x": 638, "y": 100, "w": 52, "h": 48, "kind": "hp_bar", "aimX": 664, "aimY": 126}]
        out1 = vision._update_boss_hold(hp_mob, 0.85, 0.0, 0.0, 960, 576, zones, 10.0)
        assert out1 == hp_mob
        assert vision.boss_hold is None

        # Normal mob dies -> must NOT air-shoot empty mob coordinates via boss_hold.
        out2 = vision._update_boss_hold([], 0.85, 0.0, 0.0, 960, 576, zones, 10.2)
        assert out2 == []

        # Boss motion/bossTitle target sets boss_hold and survives empty frames.
        title = np.ones((11, 352), np.uint8)
        boss_box = [{"x": 580, "y": 180, "w": 90, "h": 120, "kind": "motion", "aimX": 625, "aimY": 240, "trackId": -1, "bossTitle": title}]
        out3 = vision._update_boss_hold(boss_box, 0.85, 0.0, 0.0, 960, 576, zones, 11.0)
        assert out3 == boss_box and vision.boss_hold is not None

        # Subsequent hp_bar mob does not overwrite boss_hold anchor and preserves hold_box alongside mobs.
        out4 = vision._update_boss_hold(hp_mob, 0.85, 4.0, -2.0, 960, 576, zones, 11.2)
        assert len(out4) == 2 and out4[0] == hp_mob[0] and out4[1]["kind"] == "boss_hold"
        assert bot.select_attack_box(out4) == out4[1]
        assert abs(vision.boss_hold["cx"] - 629.0) < 1e-6 and abs(vision.boss_hold["cy"] - 238.0) < 1e-6

        out5 = vision._update_boss_hold([], 0.85, 0.0, 0.0, 960, 576, zones, 11.4)
        assert len(out5) == 1 and out5[0]["kind"] == "boss_hold" and out5[0]["aimX"] == 629 and out5[0]["aimY"] == 238
    finally:
        vision.close()


def test_top_right_play_area_not_masked_by_hud():
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot
    from play_runtime import poe2_monster_detector as md

    # Play area in top-right (nx=0.80, ny=0.16 and nx=0.76, ny=0.06) must NOT be masked.
    assert md._is_in_hud_mask(0.80, 0.16) is False
    assert md._is_in_hud_mask(0.76, 0.06) is False
    # Far-right quest/zone text & top-center boss bar MUST still be masked.
    assert md._is_in_hud_mask(0.92, 0.12) is True
    assert md._is_in_hud_mask(0.50, 0.06) is True

    frame = np.full((576, 960, 3), 125, np.uint8)
    for nx, ny in ((0.80, 0.16), (0.76, 0.06)):
        cx = int(round(960 * nx))
        bar_y = int(round(576 * ny))
        frame[bar_y - 2:bar_y + 2, cx - 15:cx + 15] = (24, 27, 130)

    _, boxes = bot.detect_monsters_with_boxes_bgr(frame)
    aims = [(b["aimX"], b["aimY"]) for b in boxes]
    assert any(abs(ax - int(round(960 * 0.80))) <= 12 and int(round(576 * 0.16)) < ay <= int(round(576 * 0.16)) + 36 for ax, ay in aims), aims
    assert any(abs(ax - int(round(960 * 0.76))) <= 12 and int(round(576 * 0.06)) < ay <= int(round(576 * 0.06)) + 36 for ax, ay in aims), aims


def test_rare_top_bar_enables_large_body_detection_priority_and_boss_hold(monkeypatch):
    import cv2
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot

    rng = np.random.default_rng(45)
    bg = cv2.GaussianBlur(rng.integers(35, 95, (576, 960, 3), np.uint8), (5, 5), 1.0)
    body = cv2.GaussianBlur(rng.integers(105, 165, (200, 160, 3), np.uint8), (5, 5), 1.0)

    def make_scene(rx, ry, mob_xy=None):
        f = bg.copy()
        f[ry:ry + 200, rx:rx + 160] = body
        if mob_xy is not None:
            mx, my = mob_xy
            f[my - 7:my + 7, mx - 20:mx + 20] = (120, 120, 120)
            f[my - 2:my + 2, mx - 15:mx + 15] = (24, 27, 130)
        return f

    rare_title = np.zeros((11, 124), np.uint8)
    rare_title[:, 30:75] = 255
    rare_hp = {"pct": 75, "alive": True}

    monkeypatch.setattr(bot, "detect_top_boss_bar_bgr", lambda *a, **kw: False)
    monkeypatch.setattr(
        bot,
        "special_bar",
        lambda *a, **kw: ("rare", rare_hp["pct"], rare_title, None) if rare_hp["alive"] else None,
    )

    f0 = make_scene(560, 140, mob_xy=(340, 260))
    f1 = make_scene(574, 140, mob_xy=(340, 260))
    _, motion_boxes = bot.detect_moving_monsters_with_boxes_bgr(f0, f1)
    assert any(b.get("largeBody") for b in motion_boxes), motion_boxes

    vision = bot.ReflexVision()
    goal = {"currentZone": "모래에 휩쓸린 습지", "zoneChanged": False}
    try:
        for i, rx in enumerate((560, 574, 588, 602)):
            f = make_scene(rx, 140, mob_xy=(340, 260))
            a = vision.analyze(f, cv2.cvtColor(f, cv2.COLOR_BGR2HSV), goal, 10.0 + i * 0.1, False, True, False)
        assert a.boss is True
        assert a.boxes and a.boxes[0].get("largeBody") is True
        assert any(b["kind"] == "hp_bar" for b in a.boxes)
        picked = bot.select_attack_box(a.boxes)
        assert picked is not None and picked.get("largeBody") is True
        orig_x, orig_y = picked["aimX"], picked["aimY"]

        # Rare freezes (0 motion) and mob disappears -> boss_hold stays active using sb[1]/100.0.
        frozen = bg.copy()
        a_hold = vision.analyze(frozen, cv2.cvtColor(frozen, cv2.COLOR_BGR2HSV), goal, 12.0, False, True, False)
        assert a_hold.boss is True
        assert len(a_hold.boxes) == 1 and a_hold.boxes[0]["kind"] == "boss_hold"
        assert abs(a_hold.boxes[0]["aimX"] - orig_x) <= 4
        assert abs(a_hold.boxes[0]["aimY"] - orig_y) <= 4

        # Rare HP drops -> boss_hold refreshes beyond initial 5s timeout.
        rare_hp["pct"] = 55
        a_prog = vision.analyze(frozen, cv2.cvtColor(frozen, cv2.COLOR_BGR2HSV), goal, 16.5, False, True, False)
        assert len(a_prog.boxes) == 1 and a_prog.boxes[0]["kind"] == "boss_hold"

        # Rare dies -> boss_hold clears immediately.
        rare_hp["alive"] = False
        a_dead = vision.analyze(frozen, cv2.cvtColor(frozen, cv2.COLOR_BGR2HSV), goal, 17.0, False, True, False)
        assert a_dead.boss is False and a_dead.boxes == []
    finally:
        vision.close()


def test_boss_motion_supports_rare_and_resets_on_target_switch_or_bar_timeout(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import cv2
    import numpy as np
    from play_runtime import boss_motion as bm

    monkeypatch.setattr(bm, "log_event", lambda *a, **k: None)

    rng = np.random.default_rng(77)
    bg = np.zeros((576, 960, 3), np.uint8)
    tex1 = cv2.GaussianBlur(rng.integers(60, 220, (70, 70, 3), np.uint8), (3, 3), 0.7)
    tex2 = cv2.GaussianBlur(rng.integers(40, 240, (70, 70, 3), np.uint8), (3, 3), 0.7)

    frame1 = bg.copy()
    frame1[205:275, 575:645] = tex1
    frame2 = bg.copy()
    frame2[245:315, 225:295] = tex2

    rare_title_1 = np.zeros((11, 124), np.uint8)
    rare_title_1[:, 12:48] = 255
    rare_title_2 = np.zeros((11, 124), np.uint8)
    rare_title_2[:, 70:112] = 255
    boss_title = np.zeros((11, 352), np.uint8)
    boss_title[:, 140:185] = 255

    bar1 = ("rare", 88, rare_title_1, None)
    bar2 = ("rare", 82, rare_title_2, None)
    bar_boss = ("boss", 95, boss_title, None)

    # Larger hp_bar mob box must be ignored; largest motion box must be seeded.
    boxes1 = [
        {"x": 140, "y": 140, "w": 180, "h": 180, "aimX": 230, "aimY": 230, "kind": "hp_bar", "blobArea": 5000},
        {"x": 300, "y": 300, "w": 40, "h": 40, "aimX": 320, "aimY": 320, "kind": "motion", "blobArea": 120},
        {"x": 575, "y": 205, "w": 70, "h": 70, "aimX": 610, "aimY": 240, "kind": "motion", "blobArea": 950},
    ]

    engine = bm.BossMotion(tmp_path)
    pt1 = engine.locate(frame1, bar1, boxes1, now=10.0, zone="모래에 휩쓸린 습지")
    assert pt1 is not None and abs(pt1[0] - 610) <= 2 and abs(pt1[1] - 240) <= 2
    assert engine.template is not None and engine.bar_kind == "rare"
    tpl1 = engine.template.copy()

    # observe() also confirms streak >= 2 on rare and injects bossTitle at boxes[0].
    zones = SimpleNamespace(forbidden=np.zeros((576, 960), np.uint8))
    analysis = SimpleNamespace(boxes=[], danger=None, patterns=[], zones=zones)
    engine.observe(frame1, bar1, "모래에 휩쓸린 습지", 10.1, 0.92, analysis)
    assert engine.streak == 1
    engine.observe(frame1, bar1, "모래에 휩쓸린 습지", 10.2, 0.92, analysis)
    assert analysis.boxes and "bossTitle" in analysis.boxes[0] and analysis.boxes[0]["trackId"] == -1

    # Brief bar loss (< 2.5s) preserves template; >= 2.5s resets template to None.
    assert engine.locate(frame1, None, boxes1, now=11.5, zone="모래에 휩쓸린 습지") is None
    assert engine.template is not None
    assert engine.locate(frame1, None, boxes1, now=12.8, zone="모래에 휩쓸린 습지") is None
    assert engine.template is None

    # Re-seed rare 1, then switch to different rare title -> resets and re-seeds from rare 2's motion box.
    assert engine.locate(frame1, bar1, boxes1, now=13.0, zone="모래에 휩쓸린 습지") is not None
    boxes2 = [
        {"x": 575, "y": 205, "w": 70, "h": 70, "aimX": 610, "aimY": 240, "kind": "hp_bar", "blobArea": 5000},
        {"x": 225, "y": 245, "w": 70, "h": 70, "aimX": 260, "aimY": 280, "kind": "motion", "blobArea": 850},
    ]
    pt2 = engine.locate(frame2, bar2, boxes2, now=13.2, zone="모래에 휩쓸린 습지")
    assert pt2 is not None and abs(pt2[0] - 260) <= 2 and abs(pt2[1] - 280) <= 2
    assert not np.array_equal(engine.template, tpl1)

    # Switch bar kind ("rare" -> "boss") with different title shape -> resets safely and re-seeds.
    pt3 = engine.locate(frame1, bar_boss, boxes1, now=13.4, zone="모래에 휩쓸린 습지")
    assert pt3 is not None and abs(pt3[0] - 610) <= 2 and abs(pt3[1] - 240) <= 2
    assert engine.bar_kind == "boss"


def test_forbidden_point_blocks_left_move_only_and_allows_rmb_skills_and_space(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot

    for key in ("STOP_FLAG", "PAUSE_FLAG", "STREAM_STATUS_FILE", "DEBUG_BOXES_FILE"):
        monkeypatch.setattr(bot, key, tmp_path / key)

    forbidden = np.zeros((576, 960), np.uint8)
    # Tab-map checkpoint icon mask near center play area.
    forbidden[292:312, 527:547] = 255
    zones = SimpleNamespace(
        forbidden=forbidden,
        transit_blocked=np.zeros((576, 960), np.uint8),
        waypoint_mask=None,
        waypoints=[],
    )

    # _aim_for_target ignores zones.forbidden (checkpoint icon) while still respecting _is_in_hud_mask.
    forb_box = {"x": 527, "y": 292, "w": 20, "h": 20, "kind": "motion", "aimX": 537, "aimY": 302, "trackId": 11, "confirmed": True}
    hud_box = {"x": 465, "y": 20, "w": 30, "h": 20, "kind": "motion", "aimX": 480, "aimY": 30, "trackId": 12, "confirmed": True}
    picked_box, picked_aim = bot._aim_for_target([forb_box], zones)
    assert picked_box == forb_box and picked_aim is not None
    assert bot._aim_for_target([hud_box], zones) == (None, None)

    shot = dict(ok=True, imageWidth=960, imageHeight=576, cropWidth=960, cropHeight=576)
    frame = np.zeros((576, 960, 3), np.uint8)
    ts = 1000.0
    goal = {"currentZone": "모래에 휩쓸린 습지"}
    quest = Mock(step=lambda f: {"currentZone": "모래에 휩쓸린 습지", "zoneChanged": False})
    nav = {"originImg": (480, 288), "centeredTab": True, "mapScale": 0.25}

    monkeypatch.setattr(bot.time, "time", lambda: ts)
    monkeypatch.setattr(bot, "game_window_matches", lambda *a: True)
    monkeypatch.setattr(bot, "load_tools_state", lambda: dict(auto_attack=True, auto_move=True))
    monkeypatch.setattr(bot, "check_all_modules_ready", lambda *a: (True, ""))
    monkeypatch.setattr(bot, "capture_game_frame", lambda **kw: (shot, frame, frame, None))
    monkeypatch.setattr(bot, "_zones_for_frame", lambda *a: zones)
    monkeypatch.setattr(bot, "ground_label_at", lambda *a: False)
    monkeypatch.setattr(bot, "detect_attack_cues", lambda *a: [])
    monkeypatch.setattr(bot, "predict_attacks", lambda *a: None)
    monkeypatch.setattr(bot, "extract_tab_fog_bgr", lambda roi, w: np.zeros(roi.shape[:2], np.uint8))
    monkeypatch.setattr(bot, "extract_tab_minimap_walls_bgr", lambda roi, *a: (np.zeros(roi.shape[:2], np.uint8), 0))
    monkeypatch.setattr(bot, "_current_target_present", lambda *a: True)
    monkeypatch.setattr(bot, "smooth_move_cursor", lambda fn, tx, ty, **kw: (tx, ty))
    monkeypatch.setattr(bot, "smooth_click", lambda fn, tx, ty, button="left", **kw: fn("click", dict(x=tx, y=ty, button=button, holdMs=30)))
    monkeypatch.setattr(bot, "log_event", Mock())

    # 1) Left-click move on zones.forbidden MUST still return FORBIDDEN_POINT.
    bot.write_json_safe(bot.DEBUG_BOXES_FILE, dict(ts=ts, mode="MOVE", boxes=[]))
    worker_move = Mock(return_value=dict(ok=True))
    monkeypatch.setattr(bot, "call_worker", worker_move)
    res_move = bot.send_frame_input(shot, frame, (537, 302), "move", None, ts, goal, quest, SimpleNamespace(danger=None, patterns=[], navigation=nav))
    assert res_move == {"ok": False, "error": "FORBIDDEN_POINT"}
    worker_move.assert_not_called()

    # 2) RMB attack on zones.forbidden MUST pass (button="right").
    bot.write_json_safe(
        bot.DEBUG_BOXES_FILE,
        dict(ts=ts, mode="COMBAT", boxes=[bot.img_box_to_screen_box(forb_box, shot)], activeAim=dict(x=537, y=302, kind="motion")),
    )
    worker_rmb = Mock(return_value=dict(ok=True))
    monkeypatch.setattr(bot, "call_worker", worker_rmb)
    res_rmb = bot.send_frame_input(shot, frame, (537, 302), "RMB", forb_box, ts, goal, quest, SimpleNamespace(danger=None, patterns=[], navigation=nav))
    assert res_rmb.get("ok") is True
    assert worker_rmb.call_args[0][0] == "click" and worker_rmb.call_args[0][1]["button"] == "right"

    # 3) Skill key ("R") on zones.forbidden MUST pass (press_key).
    skills = SimpleNamespace(confirm=lambda f, k: True, role=lambda k: "primary", slots={"R": "Escape_Shot"}, reload_keys=lambda: None, dodge_key="Space")
    worker_key = Mock(return_value=dict(ok=True))
    monkeypatch.setattr(bot, "call_worker", worker_key)
    res_key = bot.send_frame_input(
        shot, frame, (537, 302), "R", forb_box, ts, goal, quest,
        SimpleNamespace(danger=None, patterns=[], navigation=nav), skills=skills, skill_key="R",
    )
    assert res_key.get("ok") is True
    worker_key.assert_called_once_with("press_key", {"keys": "R", "holdMs": 0})

    # 4) Space dodge roll on zones.forbidden MUST pass.
    bot.write_json_safe(
        bot.DEBUG_BOXES_FILE,
        dict(ts=ts, mode="EVADE", boxes=[], bossPattern=dict(state="ROLL", escapePoint=dict(x=537, y=302))),
    )
    monkeypatch.setattr(bot, "_verify_escape", lambda *a: True)
    worker_space = Mock(return_value=dict(ok=True))
    monkeypatch.setattr(bot, "call_worker", worker_space)
    res_space = bot.send_frame_input(
        shot, frame, (537, 302), "Space", None, ts, goal, quest,
        SimpleNamespace(danger=SimpleNamespace(kind="circle"), patterns=[], navigation=nav), skills=skills,
    )
    assert res_space.get("ok") is True
    worker_space.assert_called_once_with("press_key", {"keys": "Space", "dodge": True})

    # 5) _is_in_hud_mask MUST STILL block RMB and Space with FORBIDDEN_POINT.
    bot.write_json_safe(
        bot.DEBUG_BOXES_FILE,
        dict(ts=ts, mode="COMBAT", boxes=[bot.img_box_to_screen_box(hud_box, shot)], activeAim=dict(x=480, y=30, kind="motion")),
    )
    assert bot.send_frame_input(
        shot, frame, (480, 30), "RMB", hud_box, ts, goal, quest, SimpleNamespace(danger=None, patterns=[], navigation=nav)
    ) == {"ok": False, "error": "FORBIDDEN_POINT"}
    assert bot.send_frame_input(
        shot, frame, (480, 30), "Space", None, ts, goal, quest,
        SimpleNamespace(danger=SimpleNamespace(kind="circle"), patterns=[], navigation=nav), skills=skills,
    ) == {"ok": False, "error": "FORBIDDEN_POINT"}


def test_detect_frozen_state_distinguishes_frozen_from_normal_and_chilled_moving_mobs(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot

    monkeypatch.setattr(bot, "DEBUG_BOXES_FILE", tmp_path / "reflex_debug_boxes.json")

    h, w = 576, 960
    # Warm sand/mud background (R > B, so B >= R + 16 never triggers).
    img = np.full((h, w, 3), (65, 90, 115), np.uint8)

    # 1) Frozen hp_bar mob at (300, 220): frost crystals in body ROI [aimX-22:aimX+22, y+4:y+52].
    frozen_hp_box = {
        "x": 274, "y": 210, "w": 52, "h": 54, "kind": "hp_bar",
        "aimX": 300, "aimY": 238, "trackId": 10, "hits": 2, "confirmed": True,
    }
    # Bright cyan-ice crystal patch: BGR (230, 195, 130) -> H~100, S~110, V=230, B-R=100.
    img[220:255, 282:318] = (230, 195, 130)

    # 2) Normal stationary mob on sand at (500, 220): no frost pixels.
    normal_hp_box = {
        "x": 474, "y": 210, "w": 52, "h": 54, "kind": "hp_bar",
        "aimX": 500, "aimY": 238, "trackId": 11, "hits": 2, "confirmed": True,
    }
    img[220:255, 482:518] = (60, 85, 120)

    # 3) Chilled-but-walking mob with frost pixels at (680, 220): moved > 3.2px or high flowMag.
    chilled_moving_box = {
        "x": 654, "y": 210, "w": 52, "h": 54, "kind": "hp_bar",
        "aimX": 680, "aimY": 238, "trackId": 12, "hits": 2, "confirmed": True,
    }
    img[220:255, 662:698] = (230, 195, 130)

    chilled_flow_box = {
        "x": 654, "y": 310, "w": 52, "h": 54, "kind": "motion",
        "aimX": 680, "aimY": 337, "trackId": 13, "hits": 3, "flowMag": 1.65, "confirmed": True,
    }
    img[318:355, 662:698] = (230, 195, 130)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Camera shifted by (+6, -4) since previous frame.
    prev_tracks = [
        {"id": 10, "cx": 293.0, "cy": 243.0},   # residual = hypot(300 - 299, 238 - 239) = 1.41 <= 3.2
        {"id": 11, "cx": 494.0, "cy": 242.0},   # stationary, but no frost pixels
        {"id": 12, "cx": 665.0, "cy": 242.0},   # residual = 9.0 > 3.2 (walking on ice)
        {"id": 13, "cx": 674.0, "cy": 341.0},   # residual = 0, but flowMag=1.65 >= 1.35
    ]

    assert bot.detect_frozen_state_bgr(img, hsv, frozen_hp_box, 6.0, -4.0, prev_tracks, False, False) is True
    assert bot.detect_frozen_state_bgr(img, hsv, normal_hp_box, 6.0, -4.0, prev_tracks, False, False) is False
    assert bot.detect_frozen_state_bgr(img, hsv, chilled_moving_box, 6.0, -4.0, prev_tracks, False, False) is False
    assert bot.detect_frozen_state_bgr(img, hsv, chilled_flow_box, 6.0, -4.0, prev_tracks, False, False) is False

    # Condition A: boss_hold with boss_active=True & recent_ice_hit=True -> True even without frost pixels.
    boss_hold_box = {
        "x": 420, "y": 150, "w": 50, "h": 50, "kind": "boss_hold",
        "aimX": 445, "aimY": 175, "trackId": -2, "confirmed": True,
    }
    assert bot.detect_frozen_state_bgr(img, hsv, boss_hold_box, 0.0, 0.0, [], True, True) is True
    assert bot.detect_frozen_state_bgr(img, hsv, boss_hold_box, 0.0, 0.0, [], True, False) is False

    # Priority: select_attack_box keeps bossTitle > largeBody > frozen > normal.
    frozen_tagged = dict(frozen_hp_box, frozen=True)
    normal_tagged = dict(normal_hp_box, frozen=False)
    large_tagged = dict(normal_hp_box, trackId=14, largeBody=True, frozen=False)
    title_tagged = dict(normal_hp_box, trackId=-1, bossTitle=np.ones((11, 352), np.uint8), frozen=False)
    assert bot.select_attack_box([normal_tagged, frozen_tagged]) == frozen_tagged
    assert bot.select_attack_box([frozen_tagged, large_tagged]) == large_tagged
    assert bot.select_attack_box([frozen_tagged, large_tagged, title_tagged]) == title_tagged

    # write_debug_boxes persists frozenTargets and img_box_to_screen_box preserves frozen.
    shot = {"imageWidth": 960, "imageHeight": 576, "cropX": 0, "cropY": 0, "cropWidth": 960, "cropHeight": 576}
    screen_boxes = [bot.img_box_to_screen_box(b, shot) for b in (frozen_tagged, normal_tagged)]
    assert bot.write_debug_boxes(screen_boxes, {"x": 300, "y": 238, "kind": "hp_bar"}, "COMBAT", 2)
    payload = bot.read_json_safe(bot.DEBUG_BOXES_FILE)
    assert payload["frozenTargets"] == 1
    assert payload["boxes"][0]["frozen"] is True
    assert payload["boxes"][1]["frozen"] is False


def test_frozen_target_triggers_q_w_e_combo_and_consumes_follow_up():
    from play_runtime.skill_bar import SkillBar

    bar = SkillBar()
    bar.slots = {
        "RMB": "Ice_Shot",
        "Q": "Snipers_Mark",
        "W": "Barrage",
        "E": "Snipe",
        "R": "Escape_Shot",
    }
    bar.ready = set(bar.slots)

    # Close range (distance=0.14), crowded (enemies=4), unestablished hp_bar hits=1 -> bypassed when frozen=True!
    assert bar.choose(10.0, 0.14, 4, 0.50, 0.25, False, False, frozen=True) == "Q"
    bar.used("Q", 10.0)
    assert bar.choose(10.3, 0.14, 4, 0.50, 0.25, False, False, frozen=True) == "W"
    bar.used("W", 10.3)
    assert bar.follow_up > 10.6
    # Immediately after W, E (Snipe) must fire and consume follow_up instead of RMB!
    assert bar.choose(10.6, 0.14, 4, 0.50, 0.25, False, False, frozen=True) == "E"
    bar.used("E", 10.6)
    assert bar.follow_up == 0.0
    # Once Q/W/E are all on cooldown, falls back to RMB (or area if bound).
    assert bar.choose(10.9, 0.14, 4, 0.50, 0.25, False, False, frozen=True) == "RMB"

    # Urgent retreat still takes priority even when target is frozen.
    assert bar.choose(11.0, 0.10, 4, 0.50, 0.25, True, True, frozen=True) == "R"

    # Dynamic keybind support: rebinding Q/W/E to T/F/Ctrl+E still executes mark -> buff -> channel.
    rebound = SkillBar()
    rebound.slots = {
        "RMB": "Ice_Shot",
        "T": "Snipers_Mark",
        "F": "Barrage",
        "Ctrl+E": "Snipe",
        "R": "Escape_Shot",
    }
    rebound.ready = set(rebound.slots)
    assert rebound.choose(20.0, 0.14, 4, 0.80, 0.80, False, False, frozen=True) == "T"
    rebound.used("T", 20.0)
    assert rebound.choose(20.3, 0.14, 4, 0.80, 0.80, False, False, frozen=True) == "F"
    rebound.used("F", 20.3)
    assert rebound.choose(20.6, 0.14, 4, 0.80, 0.80, False, False, frozen=True) == "Ctrl+E"
    rebound.used("Ctrl+E", 20.6)
    assert rebound.choose(20.9, 0.14, 4, 0.80, 0.80, False, False, frozen=True) == "RMB"


def test_frozen_combo_releases_volley_and_beats_strafe(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot
    from play_runtime.skill_bar import SkillBar

    worker = Mock(return_value={"ok": True})
    monkeypatch.setattr(bot, "call_worker", worker)
    monkeypatch.setattr(bot, "log_event", Mock())
    monkeypatch.setattr(bot, "combat_step", lambda *a, **kw: (540, 290))

    skills = SkillBar()
    skills.slots = {
        "RMB": "Ice_Shot",
        "Q": "Snipers_Mark",
        "W": "Barrage",
        "E": "Snipe",
        "R": "Escape_Shot",
    }
    skills.ready = set(skills.slots)

    frozen_box = {
        "x": 580, "y": 210, "w": 52, "h": 54, "kind": "boss_hold",
        "aimX": 606, "aimY": 237, "trackId": -2, "hits": 1, "misses": 0,
        "confirmed": True, "frozen": True,
    }
    perception = SimpleNamespace(
        boxes=[frozen_box],
        zones=SimpleNamespace(forbidden=np.zeros((576, 960), np.uint8)),
        navigation={"originImg": (480, 271)},
        hazards=[],
        patterns=[],
        danger=None,
    )

    volley = bot.IceVolley()
    volley.start(frozen_box, (606, 237), 9.0)
    volley.locked = True
    volley.last_step = 8.0

    # Even with volley.active & volley.locked & move_due & dist < 0.13 (strafe condition),
    # frozen target must release volley ("frozen_combo") and fire Q -> W -> E without RMB overwrite.
    action1, point1 = bot.resolve_combat_action(
        frozen_box, (606, 237), [frozen_box], perception, skills, volley,
        now=10.0, dist=0.11, hp=0.90, mp=0.90, retreat=False,
        action=None, point=None, move_due=True, just_strafed=False,
        shots_since_orbit=5, limit=3, previous_side=None,
    )
    assert action1 == "Q" and point1 == (606, 237)
    assert volley.active is False
    worker.assert_called_once_with("ice_release", {})
    skills.used("Q", 10.0)

    action2, point2 = bot.resolve_combat_action(
        frozen_box, (606, 237), [frozen_box], perception, skills, volley,
        now=10.3, dist=0.11, hp=0.90, mp=0.90, retreat=False,
        action=None, point=None, move_due=True, just_strafed=False,
        shots_since_orbit=5, limit=3, previous_side=None,
    )
    assert action2 == "W" and point2 == (606, 237)
    skills.used("W", 10.3)

    action3, point3 = bot.resolve_combat_action(
        frozen_box, (606, 237), [frozen_box], perception, skills, volley,
        now=10.6, dist=0.11, hp=0.90, mp=0.90, retreat=False,
        action=None, point=None, move_due=True, just_strafed=False,
        shots_since_orbit=5, limit=3, previous_side=None,
    )
    assert action3 == "E" and point3 == (606, 237)
    skills.used("E", 10.6)

    # Once Q/W/E are on cooldown, normal strafe / RMB resumes.
    action4, _ = bot.resolve_combat_action(
        frozen_box, (606, 237), [frozen_box], perception, skills, volley,
        now=10.9, dist=0.11, hp=0.90, mp=0.90, retreat=False,
        action=None, point=None, move_due=True, just_strafed=False,
        shots_since_orbit=5, limit=3, previous_side=None,
    )
    assert action4 == "strafe"


def test_periodic_mark_and_frozen_marked_branching_in_skill_bar_and_resolver(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot
    from play_runtime.skill_bar import SkillBar

    bar = SkillBar()
    bar.slots = {
        "RMB": "Ice_Shot",
        "Q": "Snipers_Mark",
        "W": "Barrage",
        "E": "Snipe",
        "R": "Escape_Shot",
    }
    bar.ready = set(bar.slots)

    # 1) Non-frozen combat: periodic Q fires regardless of close distance / unestablished state when not marked,
    #    and W/E are saved for frozen timing.
    assert bar.choose(10.0, 0.08, 4, 0.45, 0.20, False, False, frozen=False, marked=False) == "Q"
    bar.used("Q", 10.0)
    # Even after Q cooldown expires at 17.0, marked=True prevents duplicate Q and keeps RMB firing.
    assert bar.choose(17.0, 0.30, 1, 0.90, 0.90, True, False, frozen=False, marked=True) == "RMB"
    # Once mark is gone (marked=False), Q fires again periodically.
    assert bar.choose(17.1, 0.08, 4, 0.45, 0.20, False, False, frozen=False, marked=False) == "Q"

    # 2) Frozen combat with marked=True ("이미 q걸려있으면 we만"): skips Q and fires W -> E only.
    bar_marked = SkillBar()
    bar_marked.slots = dict(bar.slots)
    bar_marked.ready = set(bar_marked.slots)
    assert bar_marked.choose(20.0, 0.14, 2, 0.80, 0.80, True, False, frozen=True, marked=True) == "W"
    bar_marked.used("W", 20.0)
    assert bar_marked.choose(20.3, 0.14, 2, 0.80, 0.80, True, False, frozen=True, marked=True) == "E"
    bar_marked.used("E", 20.3)
    assert bar_marked.choose(20.6, 0.14, 2, 0.80, 0.80, True, False, frozen=True, marked=True) == "RMB"

    # 3) Frozen combat with marked=False ("q 안걸려있으면 q먼저사용"): fires Q -> W -> E.
    bar_unmarked = SkillBar()
    bar_unmarked.slots = dict(bar.slots)
    bar_unmarked.ready = set(bar_unmarked.slots)
    assert bar_unmarked.choose(30.0, 0.14, 2, 0.80, 0.80, True, False, frozen=True, marked=False) == "Q"
    bar_unmarked.used("Q", 30.0)
    assert bar_unmarked.choose(30.3, 0.14, 2, 0.80, 0.80, True, False, frozen=True, marked=False) == "W"
    bar_unmarked.used("W", 30.3)
    assert bar_unmarked.choose(30.6, 0.14, 2, 0.80, 0.80, True, False, frozen=True, marked=False) == "E"
    bar_unmarked.used("E", 30.6)

    # 4) Resolver: periodic Q during non-frozen IceVolley releases volley ("periodic_mark") instead of RMB overwrite.
    worker = Mock(return_value={"ok": True})
    monkeypatch.setattr(bot, "call_worker", worker)
    monkeypatch.setattr(bot, "log_event", Mock())
    monkeypatch.setattr(bot, "combat_step", lambda *a, **kw: (540, 290))

    unfrozen_unmarked = {
        "x": 580, "y": 210, "w": 52, "h": 54, "kind": "hp_bar",
        "aimX": 606, "aimY": 237, "trackId": 31, "hits": 2, "misses": 0,
        "confirmed": True, "frozen": False, "marked": False,
    }
    perception = SimpleNamespace(
        boxes=[unfrozen_unmarked],
        zones=SimpleNamespace(forbidden=np.zeros((576, 960), np.uint8)),
        navigation={"originImg": (480, 271)},
        hazards=[],
        patterns=[],
        danger=None,
    )
    volley = bot.IceVolley()
    volley.start(unfrozen_unmarked, (606, 237), 40.0)
    volley.locked = True
    volley.last_step = 40.0

    act, pt = bot.resolve_combat_action(
        unfrozen_unmarked, (606, 237), [unfrozen_unmarked], perception, bar_unmarked, volley,
        now=41.0, dist=0.22, hp=0.90, mp=0.90, retreat=False,
        action=None, point=None, move_due=False, just_strafed=False,
        shots_since_orbit=0, limit=3, previous_side=None,
    )
    assert act == "Q" and pt == (606, 237)
    assert volley.active is False
    worker.assert_called_once_with("ice_release", {})

    # 5) Resolver: frozen + marked=True skips Q and fires W -> E, then MarkTracker clears on E consumption.
    tracker = bot.MarkTracker()
    frozen_marked = {
        "x": 580, "y": 210, "w": 52, "h": 54, "kind": "hp_bar",
        "aimX": 606, "aimY": 237, "trackId": 31, "hits": 2, "misses": 0,
        "confirmed": True, "frozen": True, "marked": True,
    }
    tracker.record(frozen_marked, 41.1, boss_active=False)
    assert tracker.matches(frozen_marked, 41.5, boss_active=False) is True

    fresh_bar = SkillBar()
    fresh_bar.slots = dict(bar.slots)
    fresh_bar.ready = set(fresh_bar.slots)
    act_w, _ = bot.resolve_combat_action(
        frozen_marked, (606, 237), [frozen_marked], perception, fresh_bar, volley,
        now=42.0, dist=0.14, hp=0.90, mp=0.90, retreat=False,
        action=None, point=None, move_due=False, just_strafed=False,
        shots_since_orbit=0, limit=3, previous_side=None,
    )
    assert act_w == "W"
    fresh_bar.used("W", 42.0)
    act_e, _ = bot.resolve_combat_action(
        frozen_marked, (606, 237), [frozen_marked], perception, fresh_bar, volley,
        now=42.3, dist=0.14, hp=0.90, mp=0.90, retreat=False,
        action=None, point=None, move_due=False, just_strafed=False,
        shots_since_orbit=0, limit=3, previous_side=None,
    )
    assert act_e == "E"
    tracker.clear()
    assert tracker.matches(frozen_marked, 42.4, boss_active=False) is False


def test_mark_tracker_emblem_detection_and_tab_wall_freeze_guard(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot

    monkeypatch.setattr(bot, "DEBUG_BOXES_FILE", tmp_path / "reflex_debug_boxes.json")

    # 1) MarkTracker: trackId match, camera shift + 46px distance match, boss_target match, expiry & clear.
    tracker = bot.MarkTracker()
    box = {"x": 280, "y": 200, "w": 40, "h": 48, "kind": "hp_bar", "aimX": 300, "aimY": 224, "trackId": 77}
    tracker.record(box, 100.0, boss_active=False)
    tracker.advance(-12.0, 5.0)
    shifted_same_pos = {"x": 268, "y": 205, "w": 40, "h": 48, "kind": "hp_bar", "aimX": 292, "aimY": 229, "trackId": -1}
    far_other = {"x": 400, "y": 205, "w": 40, "h": 48, "kind": "hp_bar", "aimX": 420, "aimY": 229, "trackId": 88}
    same_tid = {"x": 400, "y": 205, "w": 40, "h": 48, "kind": "hp_bar", "aimX": 420, "aimY": 229, "trackId": 77}
    assert tracker.matches(shifted_same_pos, 102.0, boss_active=False) is True
    assert tracker.matches(far_other, 102.0, boss_active=False) is False
    assert tracker.matches(same_tid, 102.0, boss_active=False) is True
    assert tracker.matches(same_tid, 108.1, boss_active=False) is False
    assert tracker.state is None

    boss_box = {"x": 300, "y": 150, "w": 80, "h": 90, "kind": "motion", "aimX": 340, "aimY": 195, "trackId": -1, "largeBody": True}
    boss_hold = {"x": 500, "y": 260, "w": 70, "h": 80, "kind": "boss_hold", "aimX": 535, "aimY": 300, "trackId": -2}
    tracker.record(boss_box, 200.0, boss_active=True)
    assert tracker.matches(boss_hold, 201.0, boss_active=True) is True
    assert tracker.matches(boss_hold, 201.0, boss_active=False) is False

    # 2) Visual emblem detection (HSV H:42..78, S:120..255, V:145..255 and G>=R+28, G>=B+35, >=10px cluster).
    h, w = 576, 960
    img = np.full((h, w, 3), (45, 55, 65), np.uint8)
    marked_box = {"x": 400, "y": 200, "w": 44, "h": 50, "kind": "hp_bar", "aimX": 422, "aimY": 225, "trackId": 5, "marked": True}
    unmarked_box = {"x": 600, "y": 200, "w": 44, "h": 50, "kind": "hp_bar", "aimX": 622, "aimY": 225, "trackId": 6, "marked": False}
    # Neon green Sniper's Mark emblem above target: BGR (35, 220, 75) -> H~67, S~214, V=220, G-R=145, G-B=185.
    img[180:184, 418:424] = (35, 220, 75)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    assert bot.detect_mark_emblem_bgr(img, hsv, marked_box) is True
    assert bot.detect_mark_emblem_bgr(img, hsv, unmarked_box) is False

    # write_debug_boxes / img_box_to_screen_box preserve marked and markedTargets.
    shot = {"imageWidth": 960, "imageHeight": 576, "cropX": 0, "cropY": 0, "cropWidth": 960, "cropHeight": 576}
    sboxes = [bot.img_box_to_screen_box(b, shot) for b in (marked_box, unmarked_box)]
    assert bot.write_debug_boxes(sboxes, {"x": 422, "y": 225, "kind": "hp_bar"}, "COMBAT", 2)
    dbg = bot.read_json_safe(bot.DEBUG_BOXES_FILE)
    assert dbg["markedTargets"] == 1
    assert dbg["boxes"][0]["marked"] is True
    assert dbg["boxes"][1]["marked"] is False

    # 3) Tab-map cyan wall line / thin outline must NOT trigger freeze false positive; require_ice_hit enforced.
    tab_img = np.full((h, w, 3), (45, 50, 55), np.uint8)
    corpse_box = {"x": 274, "y": 210, "w": 52, "h": 54, "kind": "hp_bar", "aimX": 300, "aimY": 238, "trackId": 99}
    prev_tracks = [{"id": 99, "cx": 300.0, "cy": 238.0}]
    # Draw 2px cyan tab-map wall lines crossing the corpse ROI.
    cv2.line(tab_img, (265, 220), (335, 250), (225, 190, 80), 2)
    cv2.line(tab_img, (275, 255), (325, 215), (225, 190, 80), 2)
    tab_hsv = cv2.cvtColor(tab_img, cv2.COLOR_BGR2HSV)
    tab_walls = np.zeros((h, w), np.uint8)
    cv2.line(tab_walls, (265, 220), (335, 250), 255, 2)
    cv2.line(tab_walls, (275, 255), (325, 215), 255, 2)
    assert bot.detect_frozen_state_bgr(
        tab_img, tab_hsv, corpse_box, 0.0, 0.0, prev_tracks, False, True,
        tab_walls=tab_walls, require_ice_hit=True,
    ) is False
    # Even without tab_walls, thin 2px cyan outlines are filtered out.
    assert bot.detect_frozen_state_bgr(
        tab_img, tab_hsv, corpse_box, 0.0, 0.0, prev_tracks, False, True,
        tab_walls=None, require_ice_hit=True,
    ) is False

    # Solid frost patch requires recent_ice_hit=True when require_ice_hit=True.
    frost_img = np.full((h, w, 3), (65, 90, 115), np.uint8)
    frost_img[220:255, 282:318] = (230, 195, 130)
    frost_hsv = cv2.cvtColor(frost_img, cv2.COLOR_BGR2HSV)
    assert bot.detect_frozen_state_bgr(
        frost_img, frost_hsv, corpse_box, 0.0, 0.0, prev_tracks, False, False,
        require_ice_hit=True,
    ) is False
    assert bot.detect_frozen_state_bgr(
        frost_img, frost_hsv, corpse_box, 0.0, 0.0, prev_tracks, False, True,
        require_ice_hit=True,
    ) is True


def test_snipe_bow_flash_measurement_and_channel_climax_release(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import poe2_local_reflex_bot as bot

    for key in ("STOP_FLAG", "PAUSE_FLAG", "STREAM_STATUS_FILE", "DEBUG_BOXES_FILE"):
        monkeypatch.setattr(bot, key, tmp_path / key)

    h, w = 576, 960
    aim = (660, 220)
    cx, cy = w * 0.50, h * 0.47
    dx, dy = aim[0] - cx, aim[1] - cy
    dist = (dx * dx + dy * dy) ** 0.5
    ux, uy = dx / dist, dy / dist
    bx, by = round(cx + ux * (w * 0.032)), round(cy + uy * (h * 0.052))

    # 1) measure_snipe_bow_flash_bgr: bow-tip white/cyan-white flash scores much higher than dark aimed frame.
    dark_frame = np.full((h, w, 3), (38, 42, 48), np.uint8)
    # Paint healthy HP globe so estimate_hp_mp_ratio_bgr stays ~1.0.
    cv2.rectangle(dark_frame, (28, 495), (68, 565), (25, 25, 210), -1)

    flash_white = dark_frame.copy()
    cv2.circle(flash_white, (bx, by), 10, (255, 252, 248), -1)
    flash_cyan = dark_frame.copy()
    cv2.circle(flash_cyan, (bx, by), 10, (255, 235, 175), -1)

    base_score = bot.measure_snipe_bow_flash_bgr(dark_frame, aim)
    white_score = bot.measure_snipe_bow_flash_bgr(flash_white, aim)
    cyan_score = bot.measure_snipe_bow_flash_bgr(flash_cyan, aim)
    assert base_score < 0.05
    assert white_score > 0.45 and white_score > base_score + 0.35
    assert cyan_score > 0.35 and cyan_score > base_score + 0.25

    # 2) channel skill (E) holds with channel_start and releases immediately at ~760ms flash peak, updating est_ms.
    box = {"x": 635, "y": 195, "w": 50, "h": 50, "kind": "hp_bar", "aimX": aim[0], "aimY": aim[1], "trackId": 10, "confirmed": True}
    shot = dict(ok=True, imageWidth=w, imageHeight=h, cropWidth=w, cropHeight=h)
    ts = 500.0
    goal = {"currentZone": "모래에 휩쓸린 습지", "zoneChanged": False}
    quest = Mock(step=lambda f: goal)
    dark_hsv = cv2.cvtColor(dark_frame, cv2.COLOR_BGR2HSV)
    flash_hsv = cv2.cvtColor(flash_white, cv2.COLOR_BGR2HSV)
    bot.write_json_safe(
        bot.DEBUG_BOXES_FILE,
        dict(ts=ts, mode="COMBAT", boxes=[bot.img_box_to_screen_box(box, shot)], activeAim=dict(x=aim[0], y=aim[1], kind="hp_bar")),
    )

    monkeypatch.setattr(bot.time, "time", lambda: ts)
    monkeypatch.setattr(bot.time, "sleep", lambda *a: None)
    monkeypatch.setattr(bot, "game_window_matches", lambda *a: True)
    monkeypatch.setattr(bot, "load_tools_state", lambda: dict(auto_attack=True))
    monkeypatch.setattr(bot, "check_all_modules_ready", lambda *a: (True, ""))
    monkeypatch.setattr(bot, "_zones_for_frame", lambda *a: SimpleNamespace(forbidden=np.zeros((h, w), np.uint8), waypoint_mask=None, waypoints=[]))
    monkeypatch.setattr(bot, "detect_attack_cues", lambda *a: [])
    monkeypatch.setattr(bot, "predict_attacks", lambda *a: None)
    monkeypatch.setattr(bot, "_current_target_present", lambda *a: True)
    monkeypatch.setattr(bot, "smooth_move_cursor", lambda fn, tx, ty, **kw: (tx, ty))
    monkeypatch.setattr(bot, "log_event", Mock())

    clock = {"now": 10.0}
    monkeypatch.setattr(bot.time, "monotonic", lambda: clock["now"])

    # Guarded initial capture + 6 charging frames ending with flash peak at +760ms.
    schedule_ms = [None, 100.0, 220.0, 320.0, 500.0, 640.0, 760.0, 900.0]
    idx = {"i": 0}

    def fake_capture(**kw):
        i = idx["i"]
        idx["i"] += 1
        t_ms = schedule_ms[min(i, len(schedule_ms) - 1)]
        if t_ms is not None:
            clock["now"] = 10.0 + t_ms / 1000.0
        if t_ms == 760.0:
            return shot, flash_white, flash_hsv, None
        return shot, dark_frame, dark_hsv, None

    monkeypatch.setattr(bot, "capture_game_frame", fake_capture)

    calls = []

    def fake_worker(act, params=None, timeout=0.35):
        calls.append((act, dict(params or {})))
        return {"ok": True, "channelHeld": act in ("channel_start", "channel_keep")}

    monkeypatch.setattr(bot, "call_worker", fake_worker)
    skills = SimpleNamespace(confirm=lambda f, k: True, role=lambda k: "channel", slots={"E": "Snipe"}, reload_keys=lambda: None)
    tracker = bot.SnipeTimingTracker(est_ms=820.0)

    res = bot.send_frame_input(
        shot, dark_frame, aim, "E", box, ts, goal, quest,
        SimpleNamespace(danger=None, patterns=[]), skills=skills, skill_key="E", snipe_tracker=tracker,
    )
    assert res.get("ok") is True
    assert res["lastSnipe"]["reason"] == "climax_flash"
    assert abs(res["lastSnipe"]["heldMs"] - 760.0) < 1.0
    assert abs(tracker.est_ms - (0.72 * 820.0 + 0.28 * 760.0)) < 0.2
    actions = [c[0] for c in calls]
    assert actions[0] == "channel_start"
    assert "channel_keep" in actions
    assert actions[-1] == "channel_release"
    assert idx["i"] == 7  # stopped right at 760ms without waiting for 900ms frame

    # 3) Exception mid-charge still guarantees channel_release via finally.
    calls.clear()
    clock["now"] = 20.0
    boom_idx = {"i": 0}

    def fake_capture_boom(**kw):
        i = boom_idx["i"]
        boom_idx["i"] += 1
        if i == 0:
            return shot, dark_frame, dark_hsv, None
        clock["now"] = 20.15
        raise RuntimeError("capture_boom")

    monkeypatch.setattr(bot, "capture_game_frame", fake_capture_boom)
    try:
        bot.send_frame_input(
            shot, dark_frame, aim, "E", box, ts, goal, quest,
            SimpleNamespace(danger=None, patterns=[]), skills=skills, skill_key="E", snipe_tracker=tracker,
        )
        assert False, "Expected RuntimeError"
    except RuntimeError as exc:
        assert "capture_boom" in str(exc)
    assert [c[0] for c in calls] == ["channel_start", "channel_release"]

    # 4) Danger cue / HP drop mid-charge triggers immediate danger_release + channel_release.
    calls.clear()
    clock["now"] = 30.0
    danger_idx = {"i": 0}

    def fake_capture_danger(**kw):
        i = danger_idx["i"]
        danger_idx["i"] += 1
        if i == 0:
            return shot, dark_frame, dark_hsv, None
        clock["now"] = 30.12
        hurt_frame = dark_frame.copy()
        hurt_frame[495:565, 28:68] = (20, 20, 20)  # HP drops from ~1.0 to 0.0
        return shot, hurt_frame, dark_hsv, None

    monkeypatch.setattr(bot, "capture_game_frame", fake_capture_danger)
    res_danger = bot.send_frame_input(
        shot, dark_frame, aim, "E", box, ts, goal, quest,
        SimpleNamespace(danger=None, patterns=[]), skills=skills, skill_key="E", snipe_tracker=tracker,
    )
    assert res_danger.get("ok") is True
    assert res_danger["lastSnipe"]["reason"] == "danger_release"
    assert [c[0] for c in calls] == ["channel_start", "channel_release"]

    # 5) Legacy mock worker returning Unknown action: channel_start falls back to press_key(holdMs=round(est_ms))
    #    and call_worker expands HTTP timeout to >= holdMs/1000 + 0.45.
    monkeypatch.setattr(bot, "capture_game_frame", lambda **kw: (shot, dark_frame, dark_hsv, None))
    fb_calls = []

    def legacy_worker(act, params=None, timeout=0.35):
        fb_calls.append((act, dict(params or {})))
        if act == "channel_start":
            return {"ok": False, "error": "Unknown action: channel_start"}
        return {"ok": True}

    monkeypatch.setattr(bot, "call_worker", legacy_worker)
    res_fb = bot.send_frame_input(
        shot, dark_frame, aim, "E", box, ts, goal, quest,
        SimpleNamespace(danger=None, patterns=[]), skills=skills, skill_key="E", snipe_tracker=tracker,
    )
    assert res_fb.get("ok") is True
    assert fb_calls[-1] == ("press_key", {"keys": "E", "holdMs": round(tracker.est_ms)})


def test_call_worker_expands_timeout_for_hold_ms(tmp_path, monkeypatch):
    import json
    from play_runtime import poe2_local_reflex_bot as bot

    wf = tmp_path / "worker.json"
    wf.write_text(json.dumps({"port": 47842, "token": "tok"}), encoding="utf-8")
    monkeypatch.setattr(bot, "WORKER_FILE", wf)
    seen_timeouts = []

    class FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self):
            return b'{"ok": true}'

    def fake_urlopen(req, timeout=None):
        seen_timeouts.append(timeout)
        return FakeResp()

    monkeypatch.setattr(bot.urllib.request, "urlopen", fake_urlopen)
    out = bot.call_worker("press_key", {"keys": "E", "holdMs": 950}, timeout=0.35)
    assert out == {"ok": True}
    assert seen_timeouts == [0.95 + 0.45]


def test_crossed_narrow_bridge_without_fog_routes_to_global_fog_over_broad(monkeypatch):
    import cv2
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot
    from play_runtime import tab_atlas

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)
    atlas = tab_atlas.TabAtlas()
    walls = np.zeros((280, 280), np.uint8)
    cv2.rectangle(walls, (16, 16), (264, 264), 255, 3)
    # Dividing wall at x=140 with a narrow 8px bridge opening at y=136..144.
    # 3x3 dilation seals x=140, and add mild 1px bridge-edge noise so raw_wall alone also needs trail_core.
    cv2.line(walls, (140, 16), (140, 134), 255, 2)
    cv2.line(walls, (140, 146), (140, 264), 255, 2)
    cv2.line(walls, (136, 139), (144, 139), 255, 1)

    # Fog exists ONLY in the far North-West room (none left on the bridge).
    fog_roi = np.zeros_like(walls)
    cv2.line(fog_roi, (56, 56), (56, 120), 255, 4)

    # Observe from the South-East room (broad unwalked space remains around (210, 210)),
    # while player previously walked across the 8px bridge (trail painted across x=120..200, y=140).
    for t in range(1, 10):
        assert atlas.observe(walls, (200, 140), None, t, fog=fog_roi)
    l, t_b, _, _ = atlas.bounds
    cv2.line(atlas.trail, (l + 110, t_b + 140), (l + 205, t_b + 140), 255, 9)
    cv2.circle(atlas.trail, (l + 200, t_b + 140), 5, 255, -1)

    atlas.plan(10, bot._trace_grid_path)
    # Must choose global NW fog_band across the bridge instead of local SE broad margin.
    assert atlas.goal is not None and atlas.goal[0] < l + 100
    assert atlas.path and atlas.path[-1][0] < l + 100

    # Active goal remains routable on subsequent frames via thin_free + trail_core.
    goal_before = atlas.goal
    assert atlas.observe(walls, (200, 140), None, 11, fog=fog_roi)
    atlas.plan(11, bot._trace_grid_path)
    assert atlas.goal == goal_before and atlas.path


def test_camp_npcs_forbidden_without_stash_pair_and_interaction_labels_avoid(monkeypatch):
    import numpy as np
    from play_runtime import inventory as inv
    from play_runtime import poe2_local_reflex_bot as bot
    from play_runtime import poe2_quest_goal_matcher as gm

    # 1) Even when stash_pair is None (off-screen), camp NPCs in 모래에 휩쓸린 습지 are forbidden
    #    and OCR fallback is NOT triggered inside build_interaction_zones_bgr.
    monkeypatch.setattr(bot, "stash_pair", lambda g: None)
    monkeypatch.setattr(inv, "passive_text", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no OCR in reflex loop")))
    rng = np.random.default_rng(77)
    hood_tpl = rng.integers(10, 220, (12, 42), np.uint8)
    zarka_tpl = rng.integers(10, 220, (12, 34), np.uint8)
    monkeypatch.setattr(inv, "_label_features", lambda: {"hood": hood_tpl, "zarka": zarka_tpl, "zarkamap": zarka_tpl})

    frame = np.full((576, 960, 3), 85, np.uint8)
    frame[220:232, 310:352] = hood_tpl[:, :, None]   # hood center: (331, 226)
    frame[300:312, 620:654] = zarka_tpl[:, :, None]  # zarka center: (637, 306)

    for zname in ("", "모래에 휩쓸린 습지"):
        zones = bot.build_interaction_zones_bgr(frame, zone_name=zname)
        assert zones.forbidden[260, 331]
        assert zones.forbidden[350, 637]
        assert not zones.forbidden[260, 120]

    # 2) Camp non-combat labels are classified as avoid by is_interaction_label / classify_label_target.
    profile = gm.build_goal_profile("모래에 휩쓸린 습지", "지구라트 야영지 찾기")
    for text in ("길드 보관함", "우물", "탐험 일지", "자르카", "두건 쓴 자"):
        assert gm.is_interaction_label(text), text
        assert gm.classify_label_target(text, profile) == "avoid", text


def test_vendor_exit_dialogexit_template_recovers_without_marsh_camp(tmp_path, monkeypatch):
    import threading
    from unittest.mock import Mock
    import numpy as np
    import ui_header_detector as ui
    from play_runtime import computer as comp
    from play_runtime import inventory as inv
    from play_runtime import poe2_local_reflex_bot as bot

    tpl = inv._label_features()["dialogexit"]
    th, tw = tpl.shape
    frame = np.full((576, 960, 3), 80, np.uint8)
    # Dark dialog panel region (V < 60) matching dy+205:dy+284, dx+25:dx+185 where dx=300, dy=210 -> (560, 480)
    dx, dy = 300, 210
    px, py = 260 + dx, 270 + dy
    frame[dy + 205:dy + 284, dx + 25:dx + 185] = (20, 20, 20)
    frame[py:py + th, px:px + tw] = tpl[:, :, None]

    monkeypatch.setattr(inv, "in_marsh_camp", lambda f: False)
    expected = (px + tw // 2, py + th // 2)
    assert inv.vendor_exit(frame, "모래에 휩쓸린 습지") == expected
    assert inv.vendor_exit(frame, "붉은 숲") == expected

    # Bright background rejects false-positive dialogexit match.
    bright = frame.copy()
    bright[dy + 205:dy + 284, dx + 25:dx + 185] = (180, 180, 180)
    assert inv.vendor_exit(bright, "모래에 휩쓸린 습지") is None

    # GameComputer.close_camp_ui uses vendor_exit without Esc to click '떠나기'.
    app = comp.GameComputer(tmp_path, threading.Event())
    app.ready = lambda: True
    app.capture = lambda: (dict(imageWidth=960, imageHeight=576, cropWidth=960, cropHeight=576), frame)
    monkeypatch.setattr(comp, "log_event", Mock())
    monkeypatch.setattr(ui, "detect_ui_headers", lambda f: ui.UiHeaderState(set()))
    monkeypatch.setattr(bot, "game_window_matches", lambda s: True)
    clicked = []
    monkeypatch.setattr(bot, "smooth_click", lambda fn, x, y, **kw: fn("click", {"x": x, "y": y}))
    monkeypatch.setattr(bot, "call_worker", lambda act, p=None, **kw: clicked.append((act, p)) or {"ok": True})
    assert app.close_camp_ui(dict(imageWidth=960, imageHeight=576, cropWidth=960, cropHeight=576), frame, "모래에 휩쓸린 습지")
    assert clicked == [("click", {"x": expected[0], "y": expected[1]})]


def test_combat_timing_halved_and_continuous_orbit_kiting(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot
    from play_runtime import skill_bar

    # 1) SkillBar primary & area intervals halved, combat_move_scale configured.
    assert skill_bar.INTERVAL["primary"] == 0.06
    assert skill_bar.INTERVAL["area"] == 0.9
    assert bot.DEFAULT_TUNING["combat_move_scale"] == 0.48

    # 2) smooth_move_cursor / smooth_click / aim_and_fire_target with combat=True halve native curve duration,
    #    non-native steps/sleep, click holdMs, and aim settle delay.
    native_durations = []
    click_holds = []
    monkeypatch.setattr(bot, "_LAST_CURSOR_XY", (580, 250))

    def fake_worker(act, params):
        if act == "mouse_curve":
            native_durations.append(params["duration"])
        elif act == "click":
            click_holds.append(params["holdMs"])
        return {"ok": True}

    for _ in range(10):
        bot.smooth_click(fake_worker, 600, 260, native=True, combat=True)
    assert all(22 <= d <= 38 for d in native_durations)
    assert all(12 <= h <= 26 for h in click_holds)

    waits_combat = []
    waits_normal = []
    bot.smooth_move_cursor(fake_worker, 600, 260, start_xy=(100, 100), settle_fn=waits_combat.append, native=False, combat=True)
    bot.smooth_move_cursor(fake_worker, 600, 260, start_xy=(100, 100), settle_fn=waits_normal.append, native=False, combat=False)
    assert 3 <= len(waits_combat) <= 6
    assert sum(waits_combat) < 0.065
    assert sum(waits_combat) < sum(waits_normal)

    fire_waits = []
    bot.aim_and_fire_target(fake_worker, 610, 260, action="rmb", jitter_px=0, settle_fn=fire_waits.append, native=True, combat=True)
    assert len(fire_waits) == 1 and 0.010 <= fire_waits[0] <= 0.024

    # 3) burst_limit stays <= 2 so kiting happens every 1-2 shots.
    far_enemy = dict(aimX=720, aimY=271, vx=0, vy=0)
    assert bot.burst_limit([far_enemy], 960, 576, 0.95, 0.85, True) == 2
    assert bot.burst_limit([far_enemy], 960, 576, 0.65, 0.85, True) == 1
    assert bot.burst_limit([dict(far_enemy, aimX=680), dict(far_enemy, aimX=660)], 960, 576, 0.95, 0.85, True) == 1

    # 4) combat_step maintains circular orbit direction when previous strafe point is supplied.
    z = np.zeros((576, 960), np.uint8)
    zones = SimpleNamespace(forbidden=z.copy(), transit_blocked=z.copy())
    nav = dict(originImg=(480, 271), renderInfo=dict(wallMaskRoi=z.copy(), roiRect=(0, 0, 960, 576)))
    enemy_box = dict(aimX=620, aimY=271, x=600, y=240, w=40, h=60, trackId=1, kind="hp_bar", hits=2, misses=0)
    analysis = SimpleNamespace(
        hsv=np.full((576, 960, 3), 120, np.uint8),
        zones=zones, navigation=nav, hazards=[], patterns=[], boxes=[enemy_box], danger=None,
    )
    # Previous step was downward/clockwise-in-image (y > 271); next step should stay on y > 271 side.
    prev_cw = (440, 390)
    step_cw = bot.combat_step(analysis, (620, 271), prev_cw)
    assert step_cw is not None and step_cw[1] > 271
    # Previous step on y < 271 side keeps y < 271 orbit.
    prev_ccw = (440, 150)
    step_ccw = bot.combat_step(analysis, (620, 271), prev_ccw)
    assert step_ccw is not None and step_ccw[1] < 271

    # 5) IceVolley unlocked reposition releases volley ("reposition") and returns "strafe" after 0.26s.
    worker_calls = Mock(return_value={"ok": True})
    monkeypatch.setattr(bot, "call_worker", worker_calls)
    monkeypatch.setattr(bot, "log_event", Mock())
    skills = skill_bar.SkillBar()
    skills.slots = {"RMB": "Ice_Shot"}
    skills.ready = {"RMB"}
    volley = bot.IceVolley()
    volley.start(enemy_box, (620, 271), 10.0)
    volley.locked = False

    act_early, _ = bot.resolve_combat_action(
        enemy_box, (620, 271), [enemy_box], analysis, skills, volley,
        now=10.15, dist=0.20, hp=0.95, mp=0.95, retreat=False,
        action=None, point=None, move_due=True, just_strafed=False,
        shots_since_orbit=0, limit=2, previous_side=None,
    )
    assert act_early == "RMB" and volley.active is True

    act_repo, pt_repo = bot.resolve_combat_action(
        enemy_box, (620, 271), [enemy_box], analysis, skills, volley,
        now=10.28, dist=0.20, hp=0.95, mp=0.95, retreat=False,
        action=None, point=None, move_due=True, just_strafed=False,
        shots_since_orbit=0, limit=2, previous_side=None,
    )
    assert act_repo == "strafe" and pt_repo is not None
    assert volley.active is False
    worker_calls.assert_called_once_with("ice_release", {})


def test_continuous_fog_shrinking_atlas_inertia_seamless_arrival_and_fast_move(monkeypatch):
    import json
    from pathlib import Path
    from types import SimpleNamespace
    import cv2
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot
    from play_runtime import tab_atlas

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)

    # 1) Tuning values updated for continuous non-stopping field movement (0.10..0.20 human random delay)
    assert bot.DEFAULT_TUNING["move_interval_min"] == 0.10
    assert bot.DEFAULT_TUNING["move_interval_max"] == 0.20
    tuning_disk = json.loads((Path(bot.__file__).parent / "reflex_tuning.json").read_text(encoding="utf-8"))
    assert tuning_disk["move_interval_min"] == 0.10
    assert tuning_disk["move_interval_max"] == 0.20

    # 2) TabAtlas heading inertia & fog density prefer pushing dense forward fog, and arrived re-plans in the same tick
    atlas = tab_atlas.TabAtlas()
    walls = np.zeros((240, 320), np.uint8)
    cv2.rectangle(walls, (15, 15), (305, 225), 255, 2)
    fog = np.zeros_like(walls)
    # Dense fog block to the East, tiny 1px speck to the West
    cv2.rectangle(fog, (240, 80), (295, 160), 255, -1)
    fog[120, 40] = 255

    assert atlas.observe(walls, (140, 120), None, 1.0, fog=fog)
    assert atlas.observe(walls, (152, 120), None, 1.2, fog=fog)
    assert atlas.heading is not None and atlas.heading[0] > 0.9

    # Give atlas a current goal right within arrival distance (< 16px) and verify single plan() transitions seamlessly
    x, y = atlas.position
    atlas.set_destination((x + 8, y), 1.3, "frontier")
    atlas.plan(1.4, bot._trace_grid_path)
    assert atlas.goal is not None and atlas.goal[0] > x + 40
    assert atlas.path

    #route_outdated triggers early when remaining path length < 4 cells (< 16px)
    atlas.path = [(x + 4, y), (x + 8, y), (x + 12, y)]
    assert atlas.route_outdated()

    # 3) send_frame_input with action="move" uses fast curve (combat=True) with longer continuous hold (45..75ms)
    captured_calls = []
    monkeypatch.setattr(bot, "smooth_click", lambda fn, sx, sy, **kw: captured_calls.append(kw) or {"ok": True})
    shot = dict(ok=True, imageWidth=960, imageHeight=576, cropWidth=960, cropHeight=576)
    img = np.zeros((576, 960, 3), np.uint8)
    zones = SimpleNamespace(forbidden=np.zeros((576, 960), np.uint8), transit_blocked=np.zeros((576, 960), np.uint8), waypoint_mask=None, waypoints=[])
    analysis = SimpleNamespace(danger=None, patterns=[], navigation={"originImg": (480, 271)}, zones=zones)
    reply = bot.send_frame_input(shot, img, (600, 271), "move", None, 10.0, {}, Mock(step=lambda f: {}), analysis)
    assert reply.get("ok") is True
    assert captured_calls and captured_calls[0]["combat"] is True
    assert 45 <= captured_calls[0]["hold_ms"] <= 75

    # 4) Long-range horizontal projection reaches near screen edge (~w*0.44) and remember_route skips when atlas aligned
    v = bot.ReflexVision()
    try:
        v.atlas.aligned = True
        scene = np.full((576, 960, 3), 80, np.uint8)
        v.remember_route(scene, 2, 10.0)
        v.remember_route(scene, 2, 15.0)
        assert not v.blocked_until

        nav = dict(
            originImg=(480, 271),
            moveImg=(530, 271),
            frontierImg=(450, 271),
            goalKind="corridor",
            destinationActive=True,
            atlasPath=[(480, 271), (488, 271), (496, 271), (504, 271), (512, 271), (520, 271)],
            renderInfo=dict(usedTabRidge=True, wallGrid=np.zeros((576, 960), np.uint8), wallMaskRoi=np.zeros((576, 960), np.uint8), roiRect=(0, 0, 960, 576)),
        )
        a_long = SimpleNamespace(hsv=scene, zones=zones, navigation=nav, hazards=[], patterns=[], boxes=[])
        monkeypatch.setattr(bot, "safe_move_point", lambda a, pt: True)
        monkeypatch.setattr(bot, "ground_label_at", lambda f, pt: False)
        far_pt = v.explore_point(a_long, 20.0)
        assert far_pt is not None and far_pt[0] >= 880
        assert nav["goalImg"] == (520, 271)
        extended_pt = bot.extend_move(scene, SimpleNamespace(navigation=dict(originImg=(480, 271), goalKind="corridor"), hazards=[], patterns=[], boxes=[]), (560, 271))
        assert extended_pt[0] >= 880
    finally:
        v.close()


def test_post_combat_loot_scan_clears_cooldown_and_resumes_fast(tmp_path, monkeypatch):
    import base64
    import cv2
    import numpy as np
    from play_runtime import computer
    from play_runtime import poe2_local_reflex_bot as bot

    # 1) Ground loot label candidate detector catches bordered item label and ignores empty frame / chat HUD
    empty = np.full((576, 960, 3), 132, np.uint8)
    assert bot.detect_ground_loot_label_candidates_bgr(empty) == []

    loot_frame = empty.copy()
    cv2.rectangle(loot_frame, (462, 307), (558, 323), (0, 42, 42), -1)
    cv2.rectangle(loot_frame, (462, 307), (558, 323), (10, 210, 220), 1)
    cv2.putText(loot_frame, "RARE ITEM", (472, 318), cv2.FONT_HERSHEY_SIMPLEX, .39, (0, 255, 255), 1, cv2.LINE_AA)
    assert bot.detect_ground_loot_label_candidates_bgr(loot_frame)

    # 2) GameComputer clears stale next_scan cooldown immediately on COMBAT -> MOVE transition
    app = computer.GameComputer(tmp_path, threading.Event())
    app.local_only = True
    app.next_scan = 999.0
    app.safe_field = lambda f: True
    monkeypatch.setattr(computer, "read", lambda p: {"mode": "COMBAT", "detectedMonsters": 1, "currentZone": "습지"})
    encoded = base64.b64encode(cv2.imencode(".jpg", loot_frame)[1]).decode("ascii")
    assert app.inspect(encoded) is None
    assert app.in_combat is True

    clock = [100.0]
    monkeypatch.setattr(computer.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(computer, "read", lambda p: {"mode": "MOVE", "detectedMonsters": 0, "currentZone": "습지"})
    cards = app.inspect(encoded)
    assert isinstance(cards, dict) and len(cards) == 1
    assert app.in_combat is False
    assert abs(app.next_scan - 100.8) < 1e-6

    # After pick() completes, next_scan is 0.8s (not 3s) and app.busy() is False
    key = next(iter(cards))
    app.send_click = Mock(return_value={"ok": True, "clicked": True, "labelGone": True, "stackChanges": [], "inventory": None})
    app.save_pickup = Mock(return_value={})
    monkeypatch.setattr(computer, "log_event", Mock())
    res = app.pick(key, "rare", 100.2)
    assert res["ok"] is True
    assert abs(app.next_scan - 101.0) < 1e-6
    assert not app.busy()


def test_bag_full_without_gold_goal_authorizes_cleanup_and_triggers_on_blocked_pick(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from play_runtime import computer

    monkeypatch.setattr(computer, "log_event", Mock())
    monkeypatch.setattr(computer, "find_poe2_log_path", lambda: None)
    monkeypatch.setattr(computer, "read_latest_zone_from_log", lambda p: "모래에 휩쓸린 습지")

    # 1) gold_check=False, rare_sale_due=False, bag full -> begin_storage sets cleanup_authorized=True
    app = computer.GameComputer(tmp_path, threading.Event())
    app.gold_check = False
    app.rare_sale_due = False
    app.gear_reference = np.zeros((576, 960, 3), np.uint8)
    app.gear_reference[320:455, 622:946] = 120
    app.begin_storage(needs_equipment_space=True)
    assert app.storage == "town_portal"
    assert app.cleanup_authorized is True

    # continue_cleanup immediately drives town_portal without stalling
    app.ready = lambda: True
    app.service_cards = {"tp": ("town_portal", None)}
    app.service_image = app.gear_reference
    app.next_service = float("inf")
    app.storage_action = Mock(return_value={"ok": True})
    assert app.continue_cleanup() is True
    app.storage_action.assert_called_once()

    # 2) Failed currency pickup due to full bag (clicked=True, labelGone=False, newCells=0, no stackChanges) triggers begin_storage(True)
    app2 = computer.GameComputer(tmp_path / "pick_full", threading.Event())
    app2.gear_reference = np.zeros((576, 960, 3), np.uint8)
    app2.gear_reference[320:401, 622:946] = 110
    app2.pick_baseline = app2.gear_reference.copy()
    app2.begin_storage = Mock()
    app2.save_pickup = Mock(return_value={})

    cur_frame = np.full((576, 960, 3), 132, np.uint8)
    cv2.rectangle(cur_frame, (462, 307), (558, 323), (180, 206, 245), -1)
    cv2.rectangle(cur_frame, (462, 307), (558, 323), (10, 210, 220), 1)
    cv2.putText(cur_frame, "EXALTED ORB", (470, 318), cv2.FONT_HERSHEY_SIMPLEX, .39, (0, 0, 0), 1, cv2.LINE_AA)
    app2.cards = {"orb": computer.find_labels(cur_frame)[0]}
    app2.image = cur_frame
    app2.until = 10.0
    app2.send_click = Mock(return_value=dict(
        ok=True, clicked=True, labelGone=False, stackChanges=[],
        inventory=dict(newCells=0, free=2, gearUnchanged=True),
    ))
    app2.pick("orb", "currency", 1.0)
    app2.begin_storage.assert_called_once_with(needs_equipment_space=True)


def test_unique_boss_bar_active_reapproaches_last_seen_direction():
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import poe2_local_reflex_bot as bot

    vision = bot.ReflexVision()
    try:
        z = np.zeros((576, 960), np.uint8)
        zones = SimpleNamespace(forbidden=z.copy(), transit_blocked=z.copy(), waypoint_mask=z.copy(), waypoints=[])
        nav = dict(originImg=(480, 271), renderInfo=dict(wallMaskRoi=z.copy(), roiRect=(0, 0, 960, 576)))
        boss_bar = ("boss", 58, None, None)

        # Observe boss to the East-Northeast while boss_bar[0] == "boss"
        boss_box = {"x": 680, "y": 150, "w": 80, "h": 110, "aimX": 720, "aimY": 205, "kind": "motion", "largeBody": True}
        vision.observe_boss_target([boss_box], boss_bar, 960, 576, 10.0)
        assert vision.last_boss_seen_vec is not None and vision.last_boss_seen_vec[0] > 200
        assert vision.last_boss_seen_ts == 10.0

        # Boss moves off-screen -> boxes becomes empty, boss_bar still active at 58%, hp >= 0.45 -> reapproach!
        analysis = SimpleNamespace(
            hsv=np.full((576, 960, 3), 80, np.uint8),
            boxes=[], danger=None, patterns=[], hazards=[], zones=zones, navigation=nav,
        )
        pt = bot.boss_reapproach_point(analysis, vision, boss_bar, hp=0.78, now=12.0, w=960, h=576)
        assert pt is not None
        assert pt[0] > 480 + 120 and pt[1] < 271

        # Timeout (> 8s), low hp (< 0.45), danger active, or boss bar gone -> None
        assert bot.boss_reapproach_point(analysis, vision, boss_bar, hp=0.78, now=18.5, w=960, h=576) is None
        assert bot.boss_reapproach_point(analysis, vision, boss_bar, hp=0.40, now=12.0, w=960, h=576) is None
        assert bot.boss_reapproach_point(analysis, vision, None, hp=0.78, now=12.0, w=960, h=576) is None
        analysis.danger = SimpleNamespace(kind="circle")
        assert bot.boss_reapproach_point(analysis, vision, boss_bar, hp=0.78, now=12.0, w=960, h=576) is None
    finally:
        vision.close()


def test_tab_atlas_walkable_forward_clears_baked_walls_and_confirms_trail(monkeypatch):
    import cv2
    import numpy as np
    from play_runtime import tab_atlas

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)
    atlas = tab_atlas.TabAtlas()
    walls = np.zeros((240, 280), np.uint8)
    cv2.rectangle(walls, (12, 12), (268, 228), 255, 3)

    assert atlas.observe(walls, (100, 120), None, 1.0)
    x0, y0 = atlas.position
    # Simulate an earlier unconfirmed block + stray baked wall pixel on the open path
    atlas.blocks.append(((x0 + 10, y0), 21.0, False))
    cv2.line(atlas.baked_walls, (x0 + 4, y0 - 4), (x0 + 4, y0 + 4), 255, 3)

    # Medium-range move command (>= 45px) and actual forward movement (> 3.2px)
    atlas.command((60, 0), 1.1)
    assert atlas.pending is not None
    # Character walks east by 8px on the atlas (origin moves east to (108, 120) on the same map)
    assert atlas.observe(walls, (108, 120), (8, 0), 1.6)
    atlas.measure(1.6, bg_shift=6.0)

    # Walked path cleared baked_walls along centerline and confirmed trail, without adding blocks
    assert atlas.blocks == []
    assert int(atlas.baked_walls[y0, x0 + 4]) == 0
    assert int(atlas.trail[y0, x0 + 4]) == 255


def test_tab_atlas_baked_wall_persists_past_expiry_detours_and_projects_local_roi(monkeypatch):
    import cv2
    import math
    import numpy as np
    from concurrent.futures import Future
    from types import SimpleNamespace
    from play_runtime import poe2_local_reflex_bot as bot
    from play_runtime import tab_atlas

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)
    atlas = tab_atlas.TabAtlas()
    walls = np.zeros((240, 280), np.uint8)
    cv2.rectangle(walls, (14, 14), (266, 226), 255, 3)
    # Upper narrow passage (y=70..170) separated by partial internal walls except open at y=185..215
    cv2.line(walls, (165, 16), (165, 110), 255, 3)
    cv2.line(walls, (165, 134), (165, 175), 255, 3)
    # Invisible obstacle across the direct gap (y=110..134) at x=165! (Blank on Tab minimap)
    fog = np.zeros_like(walls)
    cv2.rectangle(fog, (210, 90), (245, 150), 255, -1)

    for t in (1.0, 1.2, 1.4):
        assert atlas.observe(walls, (152, 122), None, t, fog=fog)
    x, y = atlas.position
    atlas.set_destination((x + 60, y), 1.5, "frontier")

    # 2 failed move commands toward East (+80, 0) with <= 2.2 forward progress
    for stamp in (2.0, 3.0):
        atlas.command((80, 0), stamp)
        assert atlas.observe(walls, (151, 122), None, stamp + 0.5, fog=fog)
        atlas.measure(stamp + 0.5, bg_shift=1.0)

    # Confirmed perpendicular wall painted at hit=(x+10, y) vertically
    assert int(atlas.baked_walls[y, x + 10]) == 255
    assert int(atlas.baked_walls[y - 6, x + 10]) == 255
    assert int(atlas.baked_walls[y + 6, x + 10]) == 255
    # Safety guard: player's own position radius 5px stays clean
    assert int(atlas.baked_walls[y, x]) == 0

    # Even 120 seconds later (well past 60s blocks expiry!), blocks is empty yet route detours around baked wall
    atlas.plan(125.0, bot._trace_grid_path)
    assert atlas.blocks == []
    assert atlas.path
    # Path must detour through the south opening (y > y + 40) instead of piercing (x + 10, y)
    assert any(py > y + 40 for _, py in atlas.path)
    assert all(math.dist((px, py), (x + 10, y)) > 5 for px, py in atlas.path)

    # preview() renders baked_walls in vivid red-orange (45, 75, 245)
    preview = atlas.preview()
    l, t_b, _, _ = atlas.bounds
    assert tuple(preview[y - t_b, (x + 10) - l]) == (45, 75, 245)

    # ReflexVision._navigate merges baked_walls into wallMaskRoi & bakedMaskRoi so safe_move_point blocks it
    v = bot.ReflexVision()
    try:
        v.atlas = atlas
        v.atlas_zone = "습지"
        img = np.zeros((576, 960, 3), np.uint8)
        x0, x1, y0, y1 = bot._map_bounds(960, 576)
        roi_h, roi_w = y1 - y0, x1 - x0
        local_walls = np.zeros((roi_h, roi_w), np.uint8)
        cv2.rectangle(local_walls, (20, 20), (roi_w - 20, roi_h - 20), 255, 3)
        ox, oy = roi_w // 2, roi_h // 2
        origin_img = (x0 + ox, y0 + oy)
        nav_stub = dict(
            zone="습지",
            originImg=origin_img,
            moveImg=(origin_img[0] + 100, origin_img[1]),
            goalKind="corridor",
            pathImg=[],
            fogTargets=[],
            renderInfo=dict(
                usedTabRidge=True,
                roiRect=(x0, y0, x1, y1),
                gridW=120,
                gridH=72,
                sx=60,
                sy=36,
                wallGrid=np.zeros((72, 120), np.uint8),
                movementGrid=np.zeros((72, 120), np.uint8),
                wallMaskRoi=local_walls.copy(),
                forbiddenMaskRoi=np.zeros((roi_h, roi_w), np.uint8),
                fogMaskRoi=np.zeros((roi_h, roi_w), np.uint8),
            ),
        )
        monkeypatch.setattr(bot, "extract_tab_minimap_walls_bgr", lambda *a, **k: (local_walls.copy(), None))
        monkeypatch.setattr(bot, "choose_bfs_frontier_direction_from_map_bgr", lambda *a, **k: (2, "E", 1.0, 0.0, nav_stub))
        v.map_frame = lambda *a, **k: True
        job = Future()
        job.set_result(None)
        nav_out = v._navigate(img, img, job, job, dict(currentZone="습지", goalText=""), 126.0)
        ri_out = nav_out["renderInfo"]
        assert cv2.countNonZero(ri_out["bakedMaskRoi"]) > 0
        assert int(ri_out["wallMaskRoi"][oy, ox + 10]) == 255

        z = np.zeros((576, 960), np.uint8)
        zones = SimpleNamespace(forbidden=z, transit_blocked=z, waypoint_mask=z, waypoints=[])
        analysis = SimpleNamespace(zones=zones, hazards=[], patterns=[], boxes=[], navigation=nav_out)
        # Clicking through the newly baked wall on screen is immediately blocked by safe_move_point
        assert not bot.safe_move_point(analysis, (origin_img[0] + 180, origin_img[1]))

        dbg = bot.render_nav_debug_view_bgr(img, nav_out)
        assert np.any(np.all(dbg == np.array([45, 75, 245], np.uint8), axis=2))
    finally:
        v.close()


def test_combat_and_loot_clear_atlas_pending_without_drawing_baked_walls(monkeypatch):
    import cv2
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot
    from play_runtime import tab_atlas

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)
    v = bot.ReflexVision()
    try:
        walls = np.zeros((200, 200), np.uint8)
        cv2.rectangle(walls, (12, 12), (188, 188), 255, 3)
        assert v.atlas.observe(walls, (100, 100), None, 1.0)
        v.atlas.command((100, 0), 1.1)
        assert v.atlas.pending is not None

        # Combat boxes active -> pending is cleared immediately, zero blocks or baked_walls drawn
        boxes = [{"x": 500, "y": 240, "w": 40, "h": 50, "trackId": 1, "kind": "hp_bar"}]
        bot.sync_atlas_pending_state(v, "COMBAT", boxes, None, 1.6, 0.0)
        assert v.atlas.pending is None
        v.atlas.measure(1.6, bg_shift=0.5)
        assert not v.atlas.blocks
        assert cv2.countNonZero(v.atlas.baked_walls) == 0

        # Loot grace active -> pending is also cleared
        v.atlas.command((100, 0), 2.0)
        assert v.atlas.pending is not None
        bot.sync_atlas_pending_state(v, "MOVE", [], None, 2.5, loot_grace_until=3.0)
        assert v.atlas.pending is None
        v.atlas.measure(2.5, bg_shift=0.5)
        assert not v.atlas.blocks
        assert cv2.countNonZero(v.atlas.baked_walls) == 0
    finally:
        v.close()


def test_boss_kiting_high_shift_detects_large_body_and_beats_summoned_hp_bars():
    import cv2
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot

    rng = np.random.default_rng(123)
    bg = cv2.GaussianBlur(rng.integers(32, 112, (576, 960, 3), np.uint8), (3, 3), 0.7)
    body = cv2.GaussianBlur(rng.integers(100, 168, (200, 160, 3), np.uint8), (3, 3), 0.7)
    body[30:90, 40:120] = cv2.GaussianBlur(rng.integers(125, 172, (60, 80, 3), np.uint8), (3, 3), 0.7)
    body[110:170, 30:130] = cv2.GaussianBlur(rng.integers(75, 115, (60, 100, 3), np.uint8), (3, 3), 0.7)

    def make_kiting_scene(shift_xy, boss_xy, mobs):
        sx, sy = shift_xy
        frame = np.roll(np.roll(bg, sy, axis=0), sx, axis=1).copy()
        frame[29:41, 293:499] = (20, 22, 180)  # Top unique boss bar active
        bx, by = boss_xy
        frame[by - 100:by + 100, bx - 80:bx + 80] = body
        for mx, my in mobs:
            frame[my - 7:my + 7, mx - 20:mx + 20] = (120, 120, 120)
            frame[my - 2:my + 2, mx - 15:mx + 15] = (24, 27, 130)
        return frame

    mobs = [(310, 360), (380, 385)]
    f0 = make_kiting_scene((0, 0), (590, 240), mobs)
    f1 = make_kiting_scene((24, -8), (628, 232), mobs)  # ~25px strafe shift + 14px boss move
    assert not any(b.get("largeBody") for b in bot.detect_moving_monsters_with_boxes_bgr(f0, f1, boss_active=False)[1])
    _, high_shift_boxes = bot.detect_moving_monsters_with_boxes_bgr(f0, f1, boss_active=True)
    assert any(b.get("largeBody") for b in high_shift_boxes), high_shift_boxes

    vision = bot.ReflexVision()
    goal = {"currentZone": "모래에 휩쓸린 습지", "zoneChanged": False}
    try:
        # 4 kiting frames with ~25px camera shifts and summoned hp_bar minions present.
        for i in range(4):
            fi = make_kiting_scene((i * 24, -i * 8), (580 + i * 38, 240 - i * 8), mobs)
            a = vision.analyze(fi, cv2.cvtColor(fi, cv2.COLOR_BGR2HSV), goal, 10.0 + i * 0.12, False, True, False)
        assert a.boss is True
        assert any(b.get("largeBody") for b in a.boxes), a.boxes
        assert any(b["kind"] == "hp_bar" for b in a.boxes)
        picked = bot.select_attack_box(a.boxes)
        assert picked is not None and picked.get("largeBody") is True

        # Boss pauses (no body motion) while hp_bar minions remain -> boss_hold stays merged & prioritized.
        frozen_with_mobs = np.roll(np.roll(bg, -30, axis=0), 92, axis=1).copy()
        frozen_with_mobs[29:41, 293:499] = (20, 22, 180)
        for mx, my in mobs:
            frozen_with_mobs[my - 7:my + 7, mx - 20:mx + 20] = (120, 120, 120)
            frozen_with_mobs[my - 2:my + 2, mx - 15:mx + 15] = (24, 27, 130)
        a_hold = vision.analyze(frozen_with_mobs, cv2.cvtColor(frozen_with_mobs, cv2.COLOR_BGR2HSV), goal, 10.6, False, True, False)
        assert any(b["kind"] == "boss_hold" for b in a_hold.boxes), a_hold.boxes
        assert any(b["kind"] == "hp_bar" for b in a_hold.boxes)
        picked_hold = bot.select_attack_box(a_hold.boxes)
        assert picked_hold is not None and picked_hold["kind"] == "boss_hold"

        # Close-range surround escape still sees close hp_bar minions even when boss_hold is present.
        close_mobs = [
            {"kind": "hp_bar", "aimX": 430, "aimY": 271, "misses": 0},
            {"kind": "hp_bar", "aimX": 530, "aimY": 271, "misses": 0},
            {"kind": "hp_bar", "aimX": 480, "aimY": 215, "misses": 0},
            {"kind": "hp_bar", "aimX": 480, "aimY": 325, "misses": 0},
        ]
        assert len(bot._surrounding_enemies(close_mobs + [picked_hold], 960, 576)) == 4
    finally:
        vision.close()


def test_spectral_boss_detection_rejects_projectile_orb_and_recenter_boss_hold(monkeypatch):
    import cv2
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot

    # 1) Spectral green aura inside a dark boss silhouette is detected (even on upper-left field x~140),
    #    while a bright compact green projectile orb on bright sand is rejected.
    frame = np.full((576, 960, 3), (120, 128, 134), np.uint8)
    frame[29:41, 293:499] = (20, 22, 180)  # Active top unique boss bar
    # Boss dark silhouette at upper-left (140, 155) with spectral emerald glow
    frame[95:225, 100:182] = (26, 28, 26)
    cv2.circle(frame, (140, 138), 7, (95, 138, 42), -1)
    cv2.circle(frame, (132, 152), 5, (88, 125, 36), -1)
    # Compact bright green projectile orb on sand at (370, 165)
    cv2.circle(frame, (370, 165), 14, (135, 195, 65), -1)
    cv2.circle(frame, (370, 165), 6, (215, 250, 160), -1)
    # Minion hp_bar standing right in front of the boss
    frame[172:176, 135:165] = (24, 27, 155)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    spec = bot.detect_spectral_boss_body_bgr(frame, hsv=hsv)
    assert spec is not None
    assert 115 <= spec["aimX"] <= 165 and 130 <= spec["aimY"] <= 180
    assert spec["largeBody"] is True and spec["spectralBoss"] is True
    # Must handle mixed non-empty effects list with empty hazards (and vice versa) without TypeError.
    spec_fx = bot.detect_spectral_boss_body_bgr(
        frame, hsv=hsv, effects=[{"x": 460, "y": 240, "w": 30, "h": 30}], hazards=[],
    )
    assert spec_fx is not None
    spec_hz = bot.detect_spectral_boss_body_bgr(
        frame, hsv=hsv, effects=[], hazards=[{"x": 460, "y": 240, "w": 30, "h": 30}],
    )
    assert spec_hz is not None

    # ReflexVision confirms spectral boss in 2 frames and prioritizes it over minion hp_bar.
    vision = bot.ReflexVision()
    goal = {"currentZone": "모래에 휩쓸린 습지", "zoneChanged": False}
    try:
        vision.analyze(frame, hsv, goal, 10.0, False, True, False)
        a2 = vision.analyze(frame, hsv, goal, 10.1, False, True, False)
        picked = bot.select_attack_box(a2.boxes)
        assert picked is not None and picked.get("largeBody") is True
        assert 115 <= picked["aimX"] <= 165
        box_aim, aim_pt = bot._aim_for_target(a2.boxes, a2.zones)
        assert box_aim is not None and box_aim.get("largeBody") is True and aim_pt is not None

        # 2) When boss_hold is active and micro-motion (flowMag>=0.95, blobArea>=18) is near hold,
        #    _update_boss_hold gently recenters boss_hold toward the micro-motion center.
        vision.boss_hold = {
            "cx": 600.0, "cy": 200.0, "w": 68, "h": 98,
            "trackId": -1, "bossTitle": None, "largeBody": True,
            "last_progress_ts": 10.0, "min_ratio": 0.80,
        }
        updated = vision._update_boss_hold(
            [], 0.80, 0.0, 0.0, 960, 576, a2.zones, 11.0,
            micro_motions=[{"aimX": 630, "aimY": 216, "flowMag": 1.05, "blobArea": 24}],
        )
        assert len(updated) == 1 and updated[0]["kind"] == "boss_hold"
        assert updated[0]["aimX"] > 605 and updated[0]["aimY"] > 204
    finally:
        vision.close()


def test_local_loot_filter_does_not_pause_navigation_on_non_loot_labels(tmp_path, monkeypatch):
    import base64
    from types import SimpleNamespace
    import cv2
    import numpy as np
    from play_runtime import computer

    client = live.Live(tmp_path, threading.Event(), queue.Queue())
    app = client.computer
    app.safe_field = lambda f: True
    monkeypatch.setattr(computer, "read", lambda p: {"mode": "MOVE", "detectedMonsters": 0, "currentZone": "모래에 휩쓸린 습지"})
    monkeypatch.setattr(live, "log_event", Mock())

    frame = np.full((576, 960, 3), 132, np.uint8)
    cv2.rectangle(frame, (462, 307), (558, 323), (0, 42, 42), -1)
    cv2.rectangle(frame, (462, 307), (558, 323), (10, 210, 220), 1)
    cv2.putText(frame, "RARE ITEM", (472, 318), cv2.FONT_HERSHEY_SIMPLEX, .39, (0, 255, 255), 1, cv2.LINE_AA)
    encoded = base64.b64encode(cv2.imencode(".jpg", frame)[1]).decode("ascii")

    # Non-loot label (e.g. gold / waypoint / magic gear) must NOT arm app.busy() or navigationPaused.
    client.reader = SimpleNamespace(recognize_bgr=lambda patch, upscale=4: [{"text": "골드 14"}])
    assert app.inspect(encoded) in (None, {})
    assert not app.busy()
    assert not app.cards

    # Re-scanning the same skipped non-loot label within TTL skips OCR cleanly and keeps busy() False.
    ocr_calls = [0]
    def count_ocr(patch, upscale=4):
        ocr_calls[0] += 1
        return [{"text": "골드 14"}]
    client.reader = SimpleNamespace(recognize_bgr=count_ocr)
    app.next_scan = 0.0
    assert app.inspect(encoded) in (None, {})
    assert ocr_calls[0] == 0
    assert not app.busy()

    # Genuine pickable currency label clears local_skipped cache after clearing and DOES arm busy() for pickup.
    client.local_skipped.clear()
    client.reader = SimpleNamespace(recognize_bgr=lambda patch, upscale=4: [{"text": "엑잘티드 오브"}])
    app.next_scan = 0.0
    cards = app.inspect(encoded)
    assert isinstance(cards, dict) and len(cards) == 1
    assert app.busy()
    key = next(iter(cards))
    assert client.loot_kinds.get(key) == "currency"


def test_scroll_of_wisdom_never_picked_up_under_any_hint_and_cached_in_skipped(tmp_path):
    import cv2
    import numpy as np
    import queue
    import threading
    from types import SimpleNamespace
    from play_runtime import live, computer

    # 1) live.category rejects 감정 주문서 / Scroll of Wisdom / 주문서 under every hint color (including 노랑 / 주황):
    for hint in ("흰색", "노랑", "주황", "회색", ""):
        assert live.category(hint, "감정 주문서") is None
        assert live.category(hint, "감정주문서") is None
        assert live.category(hint, "감정 주믄서") is None
        assert live.category(hint, "Scroll of Wisdom") is None
    # Real currencies are still picked up normally:
    assert live.category("흰색", "엑잘티드 오브") == "currency"
    assert live.category("주황", "연마석") == "currency"

    # 2) live.filter_loot skips 감정 주문서 even on a yellow/orange-tinted label and caches it in computer.skipped (30s):
    client = live.Live(tmp_path, threading.Event(), queue.Queue())
    client.reader = SimpleNamespace(recognize_bgr=lambda patch, upscale=4: [{"text": "감정 주문서"}])
    frame = np.full((120, 220, 3), 25, np.uint8)
    cv2.rectangle(frame, (40, 40), (140, 58), (0, 210, 240), -1)  # yellow tint
    kept = client.filter_loot(frame, {"c1": (40, 40, 100, 18)}, 10.0)
    assert kept == {}
    assert len(client.local_skipped) == 1 and len(client.computer.skipped) == 1

    # 3) computer.read_drop_text never classifies 감정 주문서 as currency:
    reader_scroll = SimpleNamespace(recognize_bgr=lambda patch, upscale=4: [{"text": "감정 주문서"}])
    assert computer.read_drop_text(reader_scroll, frame[40:58, 40:140]) == "scroll"
    reader_orb = SimpleNamespace(recognize_bgr=lambda patch, upscale=4: [{"text": "진화의 오브"}])
    assert "currency" in computer.read_drop_text(reader_orb, frame[40:58, 40:140])


def test_v1_1_167_move_hold_random_intervals_goal_pinning_melee_escape_and_zero_mp_death(tmp_path, monkeypatch):
    import json
    import time
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock
    import cv2
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot
    from play_runtime import tab_atlas
    from play_runtime.state import ASSETS

    # 1) Worker script supports move_start / move_keep / move_release, 50..150ms post-release random delay, and strict PRESS -> KEEP (0 click) -> RELEASE invariant
    worker_ps1 = (ASSETS / "game_worker.ps1").read_text(encoding="utf-8-sig")
    assert "'move_start'" in worker_ps1 and "'move_keep'" in worker_ps1 and "'move_release'" in worker_ps1
    assert "public static bool MoveSteer" in worker_ps1 and "WatchMove" in worker_ps1 and "ReleaseMove" in worker_ps1
    assert "moveHeld" in worker_ps1
    assert "moveRng.Next(50, 151)" in worker_ps1 and "EnsurePostReleaseDelay()" in worker_ps1
    mouse_click_src = worker_ps1.split("public static void MouseClick(int x, int y, bool hasPos, string button, int clicks, int holdMs)", 1)[1].split("private static bool IsExtendedVirtualKey", 1)[0]
    assert "if (MoveHeld)" in mouse_click_src and "ReleaseMove()" in mouse_click_src and "EnsurePostReleaseDelay()" in mouse_click_src

    # 2) Human random delay tuning (move_interval_min=0.10, max=0.20) + post-release delay (0.05..0.15) + melee-only Escape_Shot tuning
    assert bot.DEFAULT_TUNING["move_interval_min"] == 0.10
    assert bot.DEFAULT_TUNING["move_interval_max"] == 0.20
    assert bot.POST_MOVE_RELEASE_CLICK_DELAY_MIN == 0.05
    assert bot.POST_MOVE_RELEASE_CLICK_DELAY_MAX == 0.15
    assert bot.DEFAULT_TUNING["w_escape_dist_ratio"] == 0.115
    assert bot.DEFAULT_TUNING["w_cooldown"] == 3.2
    samples = [bot.human_delay(0.10, 0.20) for _ in range(40)]
    assert all(0.10 <= s <= 0.20 for s in samples)
    assert len({round(s, 4) for s in samples}) >= 20  # non-uniform human random distribution
    rel_delays = [bot.human_delay(bot.POST_MOVE_RELEASE_CLICK_DELAY_MIN, bot.POST_MOVE_RELEASE_CLICK_DELAY_MAX) for _ in range(40)]
    assert all(0.05 <= d <= 0.15 for d in rel_delays)
    assert len({round(d, 4) for d in rel_delays}) >= 18

    # Fitts's Law distance-proportional extra delay: far click transition adds noticeably longer delay than near steering
    near_extras = [bot.click_distance_extra_delay((500, 270), (550, 275), ref_span=960.0) for _ in range(30)]
    far_extras = [bot.click_distance_extra_delay((140, 180), (860, 380), ref_span=960.0) for _ in range(30)]
    assert (sum(far_extras) / len(far_extras)) > (sum(near_extras) / len(near_extras)) + 0.032
    assert bot.click_distance_extra_delay(None, (500, 270)) == 0.0
    assert bot.click_distance_extra_delay((500, 270), (512, 272), ref_span=960.0) == 0.0

    # smooth_move_cursor native curve duration also scales with cursor travel distance
    dur_near = []
    dur_far = []
    for _ in range(25):
        bot._LAST_CURSOR_XY = (500, 300)
        bot.smooth_move_cursor(lambda act, p: dur_near.append(p["duration"]) or {"ok": True}, 545, 305, native=True, combat=True)
        bot._LAST_CURSOR_XY = (150, 180)
        bot.smooth_move_cursor(lambda act, p: dur_far.append(p["duration"]) or {"ok": True}, 1250, 720, native=True, combat=True)
    assert (sum(dur_far) / len(dur_far)) > (sum(dur_near) / len(dur_near)) + 15.0

    # 3) Fast verified move_hold skips secondary capture and strictly executes:
    #    move_start (1 press) -> move_keep -> move_keep (0 click, 0 extra move_start) -> move_release -> new move_start / click
    monkeypatch.setattr(bot, "STOP_FLAG", tmp_path / "stop.flag")
    monkeypatch.setattr(bot, "PAUSE_FLAG", tmp_path / "pause.flag")
    monkeypatch.setattr(bot, "STREAM_STATUS_FILE", tmp_path / "stream.json")
    monkeypatch.setattr(bot, "DEBUG_BOXES_FILE", tmp_path / "debug.json")
    monkeypatch.setattr(bot, "game_window_matches", lambda s: True)
    monkeypatch.setattr(bot, "load_tools_state", lambda: {"auto_move": True, "auto_attack": True, "auto_detect_monsters": True})
    monkeypatch.setattr(bot, "check_all_modules_ready", lambda t: (True, "ok"))
    monkeypatch.setattr(bot, "capture_game_frame", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("secondary capture should be skipped")))
    monkeypatch.setattr(bot, "ground_label_at", lambda f, pt: False)

    ts = time.time()
    (tmp_path / "stream.json").write_text(json.dumps({"supervisorMode": "local"}), encoding="utf-8")
    (tmp_path / "debug.json").write_text(json.dumps({"ts": ts, "mode": "MOVE", "boxes": []}), encoding="utf-8")

    worker_state = {"held": False, "fail_keep_unknown": False}
    worker_log = []
    def fake_worker(act, params, timeout=0.35):
        worker_log.append((act, dict(params or {})))
        if act == "move_start":
            assert not worker_state["held"], "move_start must NEVER fire while already held without prior move_release"
            worker_state["held"] = True
            return {"ok": True, "moveHeld": True}
        if act == "move_keep":
            if worker_state["fail_keep_unknown"]:
                return {"ok": False, "error": "Unknown action: move_keep"}
            assert worker_state["held"], "move_keep requires active hold"
            return {"ok": True, "moveHeld": True}
        if act == "move_release":
            worker_state["held"] = False
            return {"ok": True, "moveHeld": False}
        if act == "click":
            assert not worker_state["held"], "click must NEVER fire before move_release"
            return {"ok": True}
        return {"ok": True}
    monkeypatch.setattr(bot, "call_worker", fake_worker)

    shot = dict(ok=True, imageWidth=960, imageHeight=576, cropWidth=960, cropHeight=576)
    img = np.full((576, 960, 3), 90, np.uint8)
    zones = SimpleNamespace(forbidden=np.zeros((576, 960), np.uint8), transit_blocked=np.zeros((576, 960), np.uint8), waypoint_mask=None, waypoints=[])
    analysis = SimpleNamespace(danger=None, patterns=[], navigation={"originImg": (480, 271)}, zones=zones)

    r1 = bot.send_frame_input(shot, img, (780, 271), "move", None, ts, {}, Mock(), analysis, fast_verified_move=True, move_hold=True, move_already_held=False)
    assert r1.get("ok") is True and r1.get("moveHeld") is True and r1.get("moveHoldAction") == "move_start"
    r2 = bot.send_frame_input(shot, img, (820, 260), "move", None, ts, {}, Mock(), analysis, fast_verified_move=True, move_hold=True, move_already_held=True)
    assert r2.get("ok") is True and r2.get("moveHeld") is True and r2.get("moveHoldAction") == "move_keep"
    r3 = bot.send_frame_input(shot, img, (850, 255), "move", None, ts, {}, Mock(), analysis, fast_verified_move=True, move_hold=True, move_already_held=True)
    assert r3.get("ok") is True and r3.get("moveHeld") is True and r3.get("moveHoldAction") == "move_keep"

    # Even if move_keep fails with an error (including "Unknown action"), it NEVER falls back to click!
    worker_state["fail_keep_unknown"] = True
    r_fail = bot.send_frame_input(shot, img, (860, 255), "move", None, ts, {}, Mock(), analysis, fast_verified_move=True, move_hold=True, move_already_held=True)
    assert r_fail.get("ok") is False and r_fail.get("moveHeld") is False
    worker_state["fail_keep_unknown"] = False

    # Explicit release happens before any subsequent click or new move_start
    rel = bot.call_worker("move_release", {})
    assert rel.get("ok") is True and worker_state["held"] is False
    r4 = bot.send_frame_input(shot, img, (790, 270), "move", None, ts, {}, Mock(), analysis, fast_verified_move=True, move_hold=True, move_already_held=False)
    assert r4.get("ok") is True and r4.get("moveHoldAction") == "move_start"
    actions_seq = [a for a, _ in worker_log]
    assert "click" not in actions_seq
    assert actions_seq == [
        "mouse_curve", "move_start",
        "mouse_curve", "move_keep",
        "mouse_curve", "move_keep",
        "mouse_curve", "move_keep",
        "move_release",
        "mouse_curve", "move_start",
    ]

    # 4) Escape_Shot melee-only cap: mid-range (0.20) never triggers even if tuning is inflated to 0.26
    assert bot.can_trigger_escape("hp_bar", 0.20, 0.26, 100.0, 90.0, 1.4) is False
    assert bot.can_trigger_escape("hp_bar", 0.14, 0.26, 100.0, 90.0, 1.4) is False
    assert bot.can_trigger_escape("hp_bar", 0.10, 0.115, 100.0, 96.0, 3.2) is True

    # diagnose_and_tune_on_death caps melee tuning at <= 0.13 and >= 2.6s
    for k_name in ("LESSONS_FILE", "TUNING_FILE", "DEATH_LOG_FILE"):
        monkeypatch.setattr(bot, k_name, tmp_path / k_name)
    t_mut = dict(bot.DEFAULT_TUNING, w_escape_dist_ratio=0.125, w_cooldown=2.7)
    hist = [dict(t=time.time(), surrounded=True, hp=0.2)] * 3
    bot.diagnose_and_tune_on_death(hist, t_mut, "")
    assert t_mut["w_escape_dist_ratio"] <= 0.13
    assert t_mut["w_cooldown"] >= 2.6

    # pack_retreat rejects mid-range group (> 0.18*h = 103.6px)
    far_group = [(480 - 125, 271), (480, 271 - 125), (480 + 125, 271), (480, 271 + 125)]
    far_boxes = [dict(x=x-15, y=y-20, w=30, h=40, kind="hp_bar", aimX=x, aimY=y, confirmed=True) for x, y in far_group]
    a_pack = SimpleNamespace(
        hsv=np.full((576, 960, 3), 130, np.uint8),
        navigation=dict(originImg=(480, 271), renderInfo=dict(wallMaskRoi=np.zeros((576, 960), np.uint8), roiRect=(0, 0, 960, 576))),
        zones=zones, hazards=[], patterns=[], boxes=far_boxes,
    )
    skills_ret = SimpleNamespace(ready={"R"}, slots={"R": "Escape_Shot"}, role=lambda k: "retreat", until={})
    assert bot.pack_retreat(a_pack, far_group, skills_ret, 50.0) is None

    # 5) Goal pinning when TabAtlas goal is active even if path temporarily empties, and no unattempted record_obstruction
    v = bot.ReflexVision()
    try:
        v.atlas.aligned = True
        v.atlas.frames = 4
        v.atlas.position = (500, 500)
        v.atlas.bounds = (400, 400, 700, 700)
        v.atlas.goal = (580, 520)
        v.atlas.path = []
        v.atlas_next = 999.0
        monkeypatch.setattr(v, "map_frame", lambda *a, **kw: True)
        monkeypatch.setattr(v.atlas, "plan", lambda *a, **kw: None)
        walls_roi = np.zeros((300, 500), np.uint8)
        fog_roi = np.zeros((300, 500), np.uint8)
        nav_pin = dict(
            zone="모래에 휩쓸린 습지",
            originImg=(480, 271),
            goalImg=(310, 190),  # noisy local frontier
            pathImg=[(480, 271), (310, 190)],
            renderInfo=dict(usedTabRidge=True, fogMaskRoi=fog_roi, wallMaskRoi=walls_roi, roiRect=(230, 121, 730, 421)),
            _atlasCtx=(walls_roi, 250, 150, 230, 121),
        )
        v._apply_nav_atlas(nav_pin, {"goalText": ""}, 30.0)
        assert nav_pin["destinationActive"] is True
        assert nav_pin["goalImg"] == (560, 291)  # pinned to projected atlas.goal, not (310, 190)

        # Blocked route without stuck>=4+revisiting does NOT bake permanent wall or destroy destination
        blocked_mask = np.full((576, 960), 255, np.uint8)
        blocked_zones = SimpleNamespace(forbidden=blocked_mask, transit_blocked=blocked_mask, waypoint_mask=np.zeros((576, 960), np.uint8))
        nav_blk = dict(
            originImg=(480, 271), moveImg=None, goalKind="corridor", destinationActive=True, revisiting=False,
            atlasPath=[(480, 271), (500, 271), (520, 271), (540, 271), (560, 271)],
            renderInfo=dict(usedTabRidge=True, wallGrid=np.ones((72, 120), np.uint8), movementGrid=np.ones((72, 120), np.uint8), wallMaskRoi=blocked_mask, roiRect=(0, 0, 960, 576)),
        )
        a_blk = SimpleNamespace(hsv=np.full((576, 960, 3), 120, np.uint8), zones=blocked_zones, navigation=nav_blk, hazards=[], patterns=[], boxes=[])
        v.stuck_count = 0
        v.next_block = 0.0
        v.atlas.best = 80.0
        for step_t in (40.0, 41.0, 42.0, 43.0, 65.0):
            assert v.explore_point(a_blk, step_t) is None
        assert nav_blk["goalImg"] == (560, 271)
        assert v.atlas.goal == (580, 520)
        assert not v.atlas.baked_walls.any()
        assert len(v.atlas.failed_crossings) == 0
    finally:
        v.close()


def test_v11168_motion_detection_high_shift_tracker_and_reacquire(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from types import SimpleNamespace
    from unittest.mock import Mock
    from play_runtime import poe2_local_reflex_bot as bot
    from play_runtime.skill_bar import SkillBar

    # 1) High-shift normal monster detection (shift ~38px) + minimap overlay & player shadow suppression.
    rng = np.random.default_rng(2026)
    bg = cv2.GaussianBlur(rng.integers(45, 115, (576, 960, 3), np.uint8), (5, 5), 1.0)
    mob = cv2.GaussianBlur(rng.integers(90, 170, (68, 52, 3), np.uint8), (3, 3), 0.7)
    mob[12:56, 10:42] = cv2.GaussianBlur(rng.integers(30, 80, (44, 32, 3), np.uint8), (3, 3), 0.6)

    def make_field(sx, sy, mx, my):
        frame = np.roll(np.roll(bg, sy, axis=0), sx, axis=1).copy()
        # Simulate faint static minimap overlay lines across upper quadrants + center player & cast shadow
        cv2.polylines(frame, [np.array([[110, 100], [320, 130], [660, 115], [790, 210]])], False, (195, 185, 205), 1)
        frame[230:290, 455:505] = (40, 85, 155)
        frame[205:245, 515:575] = np.clip(frame[205:245, 515:575].astype(np.int16) - 35, 0, 255).astype(np.uint8)
        frame[my - 34:my + 34, mx - 26:mx + 26] = mob
        return frame

    f0 = make_field(0, 0, 250, 240)
    f1 = make_field(38, -6, 298, 234)  # ~38.5px camera shift + 10px monster motion
    est_dx, est_dy, est_mag = bot.estimate_background_shift_vec(f0, f1)
    assert abs(est_dx - 38.0) <= 3.0 and abs(est_dy - (-6.0)) <= 3.0, (est_dx, est_dy, est_mag)

    _, m_boxes = bot.detect_moving_monsters_with_boxes_bgr(f0, f1, bg_shift=est_mag, boss_active=False)
    assert any(abs(b["aimX"] - 298) <= 22 and abs(b["aimY"] - 234) <= 24 for b in m_boxes), m_boxes
    # Player cast shadow around (545, 225) must not create false monster detections
    assert not any(505 <= b["aimX"] <= 595 and 190 <= b["aimY"] <= 265 for b in m_boxes), m_boxes

    # 2) MonsterTracker: tolerates stationary-attacking mobs (<1px/frame) and 1 miss frame on confirmed/2-hit tracks.
    tr = bot.MonsterTracker(confirm_hits=3, max_miss_frames=3)
    det_stat = {"x": 274, "y": 200, "w": 52, "h": 68, "aimX": 300, "aimY": 234,
                "kind": "motion", "flowMag": 2.8, "flowX": 2.0, "flowY": -1.0, "coherence": 0.92}
    assert tr.update([det_stat], bg_dx=0.0, bg_dy=0.0, img_w=960, img_h=576) == []
    assert tr.update([det_stat], bg_dx=0.0, bg_dy=0.0, img_w=960, img_h=576) == []
    # Single miss at hits=2 must not wipe the track; next hit confirms immediately.
    assert tr.update([], bg_dx=0.0, bg_dy=0.0, img_w=960, img_h=576) == []
    conf = tr.update([det_stat], bg_dx=0.0, bg_dy=0.0, img_w=960, img_h=576)
    assert len(conf) == 1 and conf[0]["kind"] == "motion"
    tid = conf[0]["trackId"]
    # Confirmed track misses 1 frame then re-matches on the next frame with the same trackId.
    miss_out = tr.update([], bg_dx=0.0, bg_dy=0.0, img_w=960, img_h=576)
    assert len(miss_out) == 1 and miss_out[0]["misses"] == 1 and miss_out[0]["trackId"] == tid
    re_conf = tr.update([det_stat], bg_dx=0.0, bg_dy=0.0, img_w=960, img_h=576)
    assert len(re_conf) == 1 and re_conf[0]["trackId"] == tid and re_conf[0]["misses"] == 0

    # 3) _current_target_present + send_frame_input reacquire_motion under camera & monster shift.
    for key in ("STOP_FLAG", "PAUSE_FLAG", "STREAM_STATUS_FILE", "DEBUG_BOXES_FILE"):
        monkeypatch.setattr(bot, key, tmp_path / key)
    zones = SimpleNamespace(
        forbidden=np.zeros((576, 960), np.uint8),
        waypoint_mask=np.zeros((576, 960), np.uint8),
        waypoints=[],
    )
    box_orig = {"x": 224, "y": 206, "w": 52, "h": 68, "kind": "motion", "aimX": 250, "aimY": 240, "trackId": 77}
    # Small shift within box keeps _current_target_present True
    f_small = make_field(8, -2, 260, 238)
    assert bot._current_target_present(f0, f_small, cv2.cvtColor(f_small, cv2.COLOR_BGR2HSV), zones, box_orig, (250, 240)) is True
    # Larger shift moves mob outside old box -> reacquire_motion finds new position & send_frame_input succeeds
    f_big = make_field(26, -4, 286, 236)
    hsv_big = cv2.cvtColor(f_big, cv2.COLOR_BGR2HSV)
    assert bot._current_target_present(f0, f_big, hsv_big, zones, box_orig, (250, 240)) is False
    moved = bot.reacquire_motion(f0, f_big, hsv_big, zones, box_orig, (26.0, -4.0))
    assert moved is not None and abs(moved["aimX"] - 286) <= 6 and abs(moved["aimY"] - 236) <= 6, moved

    shot = dict(ok=True, imageWidth=960, imageHeight=576, cropWidth=960, cropHeight=576)
    ts = 100.0
    bot.write_json_safe(
        bot.DEBUG_BOXES_FILE,
        dict(ts=ts, mode="COMBAT", boxes=[bot.img_box_to_screen_box(box_orig, shot)],
             activeAim=dict(x=250, y=240, kind="motion")),
    )
    monkeypatch.setattr(bot.time, "time", lambda: ts + 0.1)
    monkeypatch.setattr(bot, "game_window_matches", lambda *a: True)
    monkeypatch.setattr(bot, "load_tools_state", lambda: dict(auto_attack=True))
    monkeypatch.setattr(bot, "check_all_modules_ready", lambda *a: (True, ""))
    monkeypatch.setattr(bot, "capture_game_frame", lambda **kw: (shot, f_big, hsv_big, None))
    monkeypatch.setattr(bot, "_zones_for_frame", lambda *a: zones)
    monkeypatch.setattr(bot, "detect_attack_cues", lambda *a: [])
    monkeypatch.setattr(bot, "predict_attacks", lambda *a: None)
    monkeypatch.setattr(bot, "aim_and_fire_target", lambda fn, x, y, **kw: fn("click", dict(x=x, y=y)))
    worker = Mock(return_value=dict(ok=True))
    monkeypatch.setattr(bot, "call_worker", worker)
    monkeypatch.setattr(bot, "log_event", Mock())
    skills = SkillBar()
    skills.slots = {"RMB": "Ice_Shot", "Q": "Snipers_Mark"}
    skills.ready = {"RMB", "Q"}
    monkeypatch.setattr(skills, "confirm", lambda *a: True)
    reply = bot.send_frame_input(
        shot, f0, (250, 240), "RMB", box_orig, ts, {"currentZone": "모래에 휩쓸린 습지"},
        Mock(step=lambda f: {"currentZone": "모래에 휩쓸린 습지"}),
        SimpleNamespace(danger=None, patterns=[]), skills=skills, skill_key="RMB",
    )
    assert reply.get("ok") is True and reply.get("correctedAim") is not None
    assert abs(reply["correctedAim"][0] - 286) <= 26 and abs(reply["correctedAim"][1] - 236) <= 34

    # 4) Unestablished normal motion target suppresses Q (Snipers_Mark) and shoots RMB directly.
    perception = SimpleNamespace(
        boxes=[box_orig], zones=zones, navigation={"originImg": (480, 271)},
        hazards=[], patterns=[], danger=None,
    )
    volley = bot.IceVolley()
    act_motion, _ = bot.resolve_combat_action(
        box_orig, (250, 240), [box_orig], perception, skills, volley,
        now=10.0, dist=0.25, hp=0.95, mp=0.95, retreat=False,
        action=None, point=None, move_due=False, just_strafed=False,
        shots_since_orbit=0, limit=3, previous_side=None,
    )
    assert act_motion == "RMB"
    hp_box = dict(box_orig, kind="hp_bar", hits=1)
    act_hp, _ = bot.resolve_combat_action(
        hp_box, (250, 240), [hp_box], perception, skills, volley,
        now=10.0, dist=0.25, hp=0.95, mp=0.95, retreat=False,
        action=None, point=None, move_due=False, just_strafed=False,
        shots_since_orbit=0, limit=3, previous_side=None,
    )
    assert act_hp == "Q"








