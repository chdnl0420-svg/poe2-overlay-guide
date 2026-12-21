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

        # Boss disappears without taking damage: holds temporarily, then times out after 5s.
        empty_boss = _make_boss_test_frame(bar_w=206, boss_xy=None)
        hsv_empty = cv2.cvtColor(empty_boss, cv2.COLOR_BGR2HSV)
        a2 = vision.analyze(empty_boss, hsv_empty, goal, 22.0, False, True, False)
        assert len(a2.boxes) == 1 and a2.boxes[0]["kind"] == "boss_hold"

        a3 = vision.analyze(empty_boss, hsv_empty, goal, 25.4, False, True, False)
        assert a3.boxes == [] and bot.select_attack_box(a3.boxes) is None

        a4 = vision.analyze(empty_boss, hsv_empty, goal, 26.0, False, True, False)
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

        # Subsequent hp_bar mob does not overwrite boss_hold anchor.
        out4 = vision._update_boss_hold(hp_mob, 0.85, 4.0, -2.0, 960, 576, zones, 11.2)
        assert out4 == hp_mob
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
