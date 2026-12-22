from types import SimpleNamespace

import numpy as np
import pytest

from play_runtime.poe2_monster_detector import detect_monster_hp_bars_bgr
from play_runtime.poe2_quest_goal_matcher import (
    build_goal_profile,
    classify_label_target,
)


SHIELD_BGR = (165, 150, 124)
BAR_XS = (210, 285, 360, 435, 510, 585)
BAR_YS = (165, 175)


@pytest.fixture
def image():
    return np.full((576, 960, 3), 20, dtype=np.uint8)


def draw_shield_bar(image, x, y, width=28, height=3):
    image[y:y + height, x:x + width] = SHIELD_BGR


def test_detect_twelve_full_shield_bars(image):
    for y in BAR_YS:
        for x in BAR_XS:
            draw_shield_bar(image, x, y)

    hits, boxes = detect_monster_hp_bars_bgr(image)

    assert len(hits) == 12
    assert len(boxes) == 12


def test_reject_long_blue_line(image):
    draw_shield_bar(image, 210, 165, width=400)

    hits, boxes = detect_monster_hp_bars_bgr(image)

    assert len(hits) == 0
    assert len(boxes) == 0


@pytest.mark.parametrize("y", [540, 550, 560, 570])
def test_reject_bottom_ui_shield_bars(image, y):
    for x in BAR_XS:
        draw_shield_bar(image, x, y)

    hits, boxes = detect_monster_hp_bars_bgr(image)

    assert len(hits) == 0
    assert len(boxes) == 0


def test_detect_shield_pack_ignoring_line_and_bottom_ui(image):
    for y in BAR_YS:
        for x in BAR_XS:
            draw_shield_bar(image, x, y)

    draw_shield_bar(image, 210, 230, width=400)

    for x in BAR_XS:
        draw_shield_bar(image, x, 550)

    hits, boxes = detect_monster_hp_bars_bgr(image)

    assert len(hits) == 12
    assert len(boxes) == 12


@pytest.fixture
def goal_profile():
    return build_goal_profile("밀림 유적", "밀림 유적에서 알바와 대화하기")


def test_goal_profile_field_talk(goal_profile):
    assert goal_profile["fieldTalk"] == "알바"


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("알바", "goal"),
        ("체크포인트", "avoid"),
        ("알바의 보관함", "avoid"),
    ],
)
def test_classify_goal_label(goal_profile, label, expected):
    assert classify_label_target(label, goal_profile) == expected



def test_other_zone_and_pack_shot():
    from play_runtime.poe2_local_reflex_bot import finish_pending_shot
    assert not build_goal_profile("밀림 유적","야영지에서 알바와 대화하기").get("fieldTalk")
    box = dict(kind="hp_bar",aimX=300,aimY=200)
    skills = SimpleNamespace(role=lambda key: "primary" if key=="RMB" else "mark")
    assert finish_pending_shot("RMB","click",{},box,.2,None,skills)
    assert not finish_pending_shot("RMB","click",{},box,.6,None,skills)
    assert not finish_pending_shot("RMB","click",{},box,.2,SimpleNamespace(active=True),skills)


def test_drop_priority_and_route():
    from types import SimpleNamespace
    from play_runtime.loot_return import LootReturn, pickup_allowed

    agent = SimpleNamespace(
        mode="COMBAT",
        detectedMonsters=1,
        lastHpRatio=1.0,
        bossPattern=False,
    )

    assert pickup_allowed(vars(agent))

    agent.detectedMonsters = 2
    assert not pickup_allowed(vars(agent))

    agent.detectedMonsters = 1
    agent.bossPattern = True
    assert not pickup_allowed(vars(agent))

    now = 1000.0
    q = LootReturn()
    q.remember((100, 100), [(200, 300, 50, 13)], now)

    assert q.next_point((200, 200), now + 1) == (100, 100)
    assert q.next_point((117, 100), now + 2) is None
    assert q.scan_until > now + 2
    assert q.next_point((200, 200), now + 3) is None

    q = LootReturn()
    q.remember((100, 100), [(200, 300, 50, 13)], now)
    assert q.next_point((200, 200), now + 100) is None


@pytest.mark.parametrize("n", range(1, 31))
def test_hp_fill(n):
    image = np.full((576, 960, 3), (50, 50, 50), dtype=np.uint8)
    image[207:210, 400:430] = (20, 20, 35)
    image[207:210, 400:400 + n] = (18, 18, 145)

    _, targets = detect_monster_hp_bars_bgr(image)

    assert len(targets) == 1, (n, targets)
    assert abs(targets[0]["aimX"] - 415) <= 3, (n, targets)


def test_hp_no_tip():
    image = np.full((576, 960, 3), (50, 50, 50), dtype=np.uint8)
    image[207:210, 400:430] = (20, 20, 35)

    assert not detect_monster_hp_bars_bgr(image)[1]


@pytest.mark.parametrize("n", [1, 2])
def test_hp_no_track(n):
    image = np.full((576, 960, 3), (50, 50, 50), dtype=np.uint8)
    image[207:210, 400:400 + n] = (18, 18, 145)

    assert not detect_monster_hp_bars_bgr(image)[1]



def test_fresh_attack_frame():
    from play_runtime.field_scan import FieldScan
    now = [10.0]
    stopped = [False]
    scan = FieldScan(
        capture=lambda: None,
        detect=lambda *args: None,
        motion=lambda *args: None,
        stopped=lambda: stopped[0],
        clock=lambda: now[0],
    )

    assert scan.attack_frame(0) is None

    shot = {"frameId": 7}
    img, hsv = object(), object()
    scan._captured = (10.0, (shot, img, hsv, "monster"))

    now[0] = 10.05
    frame = scan.attack_frame(6)
    assert frame == (shot, img, hsv, "monster")
    assert frame[0] is not shot
    assert scan.attack_frame(6) == frame
    assert scan.attack_frame(7) is None
    assert scan.attack_frame(8) is None

    stopped[0] = True
    assert scan.attack_frame(6) is None

    stopped[0] = False
    now[0] = 10.121
    assert scan.attack_frame(6) is None


def test_layered_shield_with_fire_background(image):
    image[120:129, 416:444] = np.array([
        (21,29,47), (9,19,38), (76,87,107), (125,136,160), (88,99,131),
        (89,100,145), (14,27,89), (24,55,123), (30,65,140)
    ], dtype=np.uint8)[:, None, :]
    _, bars = detect_monster_hp_bars_bgr(image)
    assert len(bars) == 1 and bars[0]["aimX"] == 430


def test_hold_loss_only_once_on_fresh_safe_point(image):
    from play_runtime.poe2_local_reflex_bot import lost_hold_aim
    zones = SimpleNamespace(forbidden=image[:, :, 0] * 0)
    box = dict(kind="hp_bar", trackId=5, barPixels=18)
    volley = SimpleNamespace(active=True, target=5, aim=(390,200), last_seen=1, last_box=box)
    assert lost_hold_aim(volley, [], 1.2, image.shape, zones)[1] == volley.aim
    assert not lost_hold_aim(volley, [box], 1.2, image.shape, zones)
    assert not lost_hold_aim(volley, [], 1.6, image.shape, zones)
    zones.forbidden[200,390] = 255
    assert not lost_hold_aim(volley, [], 1.2, image.shape, zones)
    volley.active = False
    assert not lost_hold_aim(volley, [], 1.2, image.shape, zones)


def test_background_empty():
    from play_runtime.bar_detail import empty_bar_candidates
    img = np.full((576, 960, 3), 60, dtype=np.uint8)

    assert empty_bar_candidates(img) == []

    # Empty dark-red track with no bright red tip.
    img[200:203, 400:428] = (20, 20, 35)

    # Long horizontal line.
    img[250:253, 300:380] = (20, 20, 35)

    # Quest tracker region.
    img[150:153, 780:808] = (20, 20, 35)

    # Insufficient red-green differential.
    img[300:303, 450:478] = (20, 20, 22)

    # Outside the vertical search region.
    img[500:503, 400:428] = (20, 20, 35)

    assert img[:, :, 2].max() == 60
    assert empty_bar_candidates(img) == [(400, 200, 28)]


def test_native_sliver():
    from play_runtime.bar_detail import native_sliver
    scale = 3
    crop = np.zeros((42 * scale, 82 * scale, 3), dtype=np.uint8)
    x, y = 75, 45
    expected = (x + 2, y - 1)

    assert native_sliver(crop, scale, expected) is None

    crop[y:y + 6, x:x + 1] = (8, 20, 160)
    assert native_sliver(crop, scale, expected) is None

    crop[y:y + 6, x + 1:x + 90] = (8, 18, 36)
    assert native_sliver(crop, scale, expected) == (x, y, 1)

    uniform = crop.copy()
    uniform[:, x + 1:x + 90] = (8, 18, 36)
    assert native_sliver(uniform, scale, expected) is None

    short = crop.copy()
    short[:, x + 40:] = 0
    assert native_sliver(short, scale, expected) is None

    wide = crop.copy()
    wide[y:y + 6, x:x + 7] = (8, 20, 160)
    assert native_sliver(wide, scale, expected) is None

    assert native_sliver(crop, scale, (x + 43, y)) is None
    assert native_sliver(crop, scale, (x, y + 28)) is None


def test_unique_top_bar_does_not_lock_cursor(image):
    from play_runtime import poe2_local_reflex_bot as bot
    import cv2
    image[29:41,293:666] = (12,14,110)
    cv2.putText(image,"Unique",(453,38),0,.35,(60,170,245),1)
    assert bot.IceVolley.signature(image) is None
    assert bot.hover_target(image,{},None,("boss",90,None),None,1) == (None,None)


def test_wait_for_attack():
    import threading
    import time
    from unittest.mock import Mock
    from play_runtime.field_scan import FieldScan

    scan = FieldScan(
        capture=Mock(),
        detect=Mock(),
        motion=Mock(),
        stopped=lambda: False,
    )
    frame = (dict(frameId=9), None, None, "")

    def publish():
        with scan._cv:
            scan._captured = (time.monotonic(), frame)
            scan._cv.notify_all()

    with scan._cv:
        thread = threading.Thread(target=publish)
        thread.start()
        result = scan.next_attack_frame(8, timeout=1.0)

    thread.join()
    assert result == frame
    assert scan.next_attack_frame(8, timeout=0) == frame
    assert scan.next_attack_frame(9, timeout=0) is None
