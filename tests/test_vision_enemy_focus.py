import cv2
import numpy as np

from play_runtime.vision_enemy_focus import EnemyFocus


def field(rare=True):
    frame = np.zeros((576, 960, 3), np.uint8)
    if rare:
        cv2.putText(frame, "RARE", (466, 22), cv2.FONT_HERSHEY_SIMPLEX, .35,
                    (45, 135, 175), 1, cv2.LINE_8)
    header = ((395, 13, 11), np.ones((11, 126), bool), 80)
    return frame, header


def test_tracks_only_the_same_current_bar_with_camera_motion_and_expires():
    frame, header = field()
    focus = EnemyFocus()
    bar = (510, 210, 58)
    assert focus.observe(frame, [bar, (600, 190, 44)], (510, 234), 0j, 2., header) == (bar, ("rare_focus",))
    moved = (487, 203, 49)
    assert focus.observe(frame, [moved], None, 23+7j, 2.25, None) == (moved, ("rare_focus",))
    assert focus.observe(frame, [moved], None, 0j, 3.1, None) == (None, ())


def test_cursor_conflict_overlap_and_unobserved_bars_clear_focus():
    frame, header = field()
    focus = EnemyFocus()
    a, b = (504, 210, 40), (510, 213, 50)
    assert focus.observe(frame, [a, b], (508, 234), 0j, 3., header) == (None, ())
    assert focus.observe(frame, [a], None, 0j, 3.1, header) == (a, ("rare_focus",))
    assert focus.observe(frame, [a, b], None, 0j, 3.2, None) == (None, ())
    assert focus.observe(frame, [a], (710, 400), 0j, 3.3, header) == (None, ())
    assert focus.observe(frame, [], (504, 234), 0j, 3.4, header) == (None, ())


def test_boss_header_needs_its_distinct_wide_frame_even_without_bars():
    frame, normal = field(False)
    focus = EnemyFocus()
    boss = ((38, 12, 15), normal[1], 325)
    assert focus.observe(frame, [], None, 0j, 1., boss) == (None, ("boss_visible",))
    assert focus.observe(frame, [], None, 0j, 2., normal) == (None, ())


def test_replaced_or_lost_bar_never_transfers_previous_priority():
    frame, header = field()
    focus = EnemyFocus()
    a, b = (504, 210, 27), (504, 212, 65)
    focus.observe(frame, [a], None, 0j, 1., header)
    assert focus.observe(frame, [b], None, 0j, 1.25, None) == (None, ())
    assert focus.observe(frame, [a], None, 0j, 1.5, None) == (None, ())




def test_split_ice_icon_requires_its_centered_counter_and_current_target():
    frame, header = field(False)
    bar = (522, 199, 40)
    icon = np.zeros((15, 15), np.uint8)
    cv2.fillPoly(icon, [np.array([(2, 3), (5, 1), (5, 6), (4, 12), (8, 13), (3, 14), (2, 12)])], 1)
    cv2.fillPoly(icon, [np.array([(8, 2), (10, 0), (12, 3), (10, 7), (9, 8),
                                  (11, 10), (10, 11), (7, 12), (7, 5)])], 1)
    frame[58:73, 422:437][icon.astype(bool)] = (202, 159, 73)
    frame[75:80, 429] = 178
    frame[79, 428:431] = 178
    focus = EnemyFocus()
    assert focus.observe(frame, [bar], (522, 223), 0j, 1., header) == (bar, ("frozen_focus",))
    assert focus.observe(frame, [], None, 0j, 1.1, header) == (None, ())
    frame[74:79, 423:426] = 178
    frame[75:78, 434] = 178
    assert focus.observe(frame, [bar], (522, 223), 0j, 1.2, header) == (None, ())
    frame[58:73, 422:437] = 0
    cv2.circle(frame, (429, 66), 6, (202, 159, 73), -1)
    frame[74:81, 422:437] = 0
    frame[75:80, 429] = 178
    assert focus.observe(frame, [bar], (522, 223), 0j, 1.4, header) == (None, ())




def test_missing_cursor_can_follow_verified_header_only_if_one_bar_matches():
    frame, header = field()
    focus = EnemyFocus()
    a, far = (500, 210, 58), (700, 310, 50)
    assert focus.observe(frame, [a, far], (500, 234), 0j, 1., header)[0] == a
    moved = (493, 212, 52)
    assert focus.observe(frame, [moved, far], None, 7-2j, 1.3, header) == (moved, ("rare_focus",))
    different = (header[0], np.zeros_like(header[1]), header[2])
    assert focus.observe(frame, [moved, far], None, 0j, 1.4, different) == (None, ())


def test_dead_or_fully_empty_overhead_never_gains_focus():
    frame, header = field()
    assert EnemyFocus().observe(frame, [(500, 210, 0)], (500, 234), 0j, 1., header) == (None, ())


def braccus_scene(points):
    yy, xx = np.indices((576, 960))
    frame = cv2.cvtColor(((xx // 19 + yy // 17) % 2 * 38 + 30).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    name = np.zeros((15, 126), bool)
    rows = (0xc0, 0x200242820, 0x2002469e3, 0x200248820, 0x238000880, 0x200000800, 0x200000000)
    for y, row in enumerate(rows):
        name[5+y, 47:81] = [ch == "1" for ch in f"{row:034b}"]
    for x, y in points:
        cv2.ellipse(frame, (x, y), (17, 24), 12, 0, 360, (112, 53, 124), -1)
        cv2.ellipse(frame, (x + 14, y), (7, 11), 12, 0, 360, (43, 130, 174), 3)
    return frame, ((39, 11, 15), name, 325)


def test_barless_boss_location_needs_unique_body_separate_from_camera_and_avatar():
    focus = EnemyFocus()
    def see(points, now, shift=0j, other_name=False):
        frame, header = braccus_scene(points)
        if other_name:
            header[1][:] = False
        assert focus.observe(frame, [], None, shift, now, header) == (None, ("boss_visible",))
        return focus.boss_point
    assert see([(355, 170)], 10.) is None
    assert see([(348, 170)], 10.2, 7+0j) is None
    pt = see([(356, 175)], 10.4)
    assert pt and abs(complex(*pt) - (356+175j)) < 5
    assert see([(356, 175)], 10.45) == pt
    assert see([(361, 180), (600, 245)], 10.6) is None
    assert see([(364, 183)], 10.8) is None
    assert see([(369, 185)], 11., other_name=True) is None
    assert see([(480, 221)], 11.2) is None
    assert see([(485, 221)], 11.4) is None
    assert see([(365, 176)], 11.6) is None
    assert see([(373, 180)], 13.) is None
    frame, header = braccus_scene([(380, 183)])
    focus.observe(255-frame, [], None, 0j, 13.2, header)
    assert focus.boss_point is None


def test_boss_freeze_needs_boss_header_and_repeated_counted_icon_without_small_bar(monkeypatch):
    from play_runtime import vision_enemy_focus
    frame, header = braccus_scene([])
    focus = EnemyFocus()
    monkeypatch.setattr(vision_enemy_focus, "_frozen_icon", lambda f: True)
    assert focus.observe(frame, [], None, 0j, 1., header) == (None, ("boss_visible",))
    assert focus.observe(frame, [], None, 0j, 1.3, header) == (None, ("boss_visible", "boss_frozen"))
    assert focus.boss_frozen and focus.boss_point is None
    focus.observe(frame, [], None, 0j, 1.6, None)
    assert not focus.boss_frozen


def test_partial_boss_garment_requires_motion_and_cannot_replace_a_full_match():
    from play_runtime.vision_enemy_focus import _braccus_body
    def sample(partial,full=()):
        f,h=braccus_scene(full)
        for x,y in partial:
            cv2.ellipse(f,(x,y),(8,5),0,0,360,(112,53,124),-1)
            cv2.rectangle(f,(x+10,y-3),(x+12,y+3),(43,130,174),-1)
        return f,h
    tracker=EnemyFocus()
    for t,x in [(1.,290),(1.2,290),(1.4,305)]:
        frame,header=sample([(x,167)])
        tracker.observe(frame,(),None,0j,t,header)
        if t<1.4:
            assert tracker.boss_point is None
    assert tracker.boss_point==(305,167)
    f,h=sample([(305,167),(590,213)])
    assert _braccus_body(f,h[1]) is None
    f,h=sample([(305,167)],[(620,182)])
    assert abs(_braccus_body(f,h[1])-(620+182j))<5
    f,h=sample([(476,218)])
    assert _braccus_body(f,h[1]) is None
