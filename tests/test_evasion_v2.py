from play_runtime import vision_exam_v2 as exam


def test_only_verified_onsets():
    walk = dict(kind="walk", action="move_left")
    shot = dict(kind="escape_shot", action="skill_6")
    assert exam._annotation(walk, ["move_left"], []) == walk
    assert exam._annotation(shot, ["skill_6"], []) == shot
    assert not exam._annotation(walk, ["move_left"], ["move_left"])
    assert not exam._annotation(walk, ["move_right"], [])
    assert not exam._annotation(dict(shot, kind="walk"), ["skill_6"], [])
    assert not exam._annotation(None, ["skill_6"], [])


def test_exact_action_edges_only_and_no_ordinary_walk_penalty():
    events = [(0.25, "walk", "move_left"), (.5, "walk", "move_left"),
              (.75, "escape_shot", "skill_6")]
    times = [0, .25, .5, .75, 1]
    predictions = [["move_left"], ["move_left"], ["move_left"], ["skill_5"], ["skill_6"]]
    assert exam._matches(events, times, predictions) == dict(walk=1, escape_shot=1)
    predictions = [["move_right", "skill_6"]] * 5
    assert exam._matches(events, times, predictions) == dict(walk=0, escape_shot=0)
