import numpy as np

from play_runtime import poe2_quest_goal_matcher as matcher
from play_runtime.portal_navigation import allowed_exit


QUEST = "아자크 습지대(으)로 이동하기"


def test_story_route():
    for zone, target, hop in [
        ("지구라트 야영지", QUEST, "밀림 유적"),
        ("밀림 유적", "부족의 복수 " + QUEST, "들끓는 불모지"),
        ("들끓는 불모지", QUEST, "아자크 습지대"),
        ("독액 지하실", QUEST, "밀림 유적"),
        ("밀림 유적", "침수된 도시로 이동하기", "지구라트 야영지"),
    ]:
        profile = matcher.build_goal_profile(zone, target, [hop, "오물의 정점"])
        goal = dict(currentZone=zone, goalProfile=profile)
        assert matcher.canonical_exit(hop, profile) == hop
        assert allowed_exit(hop, goal)
        assert not allowed_exit(hop, dict(goal, farmingMode=True))
        profile["avoidKeywords"].append(hop)
        assert not allowed_exit(hop, goal)


def test_restart_history(tmp_path):
    path = tmp_path / "client.txt"
    scenes = ["아자크 습지대", "Character Selection", "독액 지하실", "들끓는 불모지",
              "물에 잠긴 도시", "오물의 정점", "(null)", "밀림 유적"]
    path.write_text("".join(f"[INFO Client 1] [SCENE] Set Source [{z}]\n" for z in scenes), encoding="utf8")
    tracker = matcher.QuestGoalTracker(path, ocr_fn=lambda _: [])
    goal = tracker.step(None)
    assert tracker.visited_zones == scenes[2:6]
    assert not allowed_exit("독액 지하실", goal)
    assert allowed_exit("들끓는 불모지", goal)
    with path.open("a", encoding="utf8") as stream:
        stream.write("[SCENE] Set Source [CharacterSelect]\n[SCENE] Set Source [밀림 유적]\n")
    assert allowed_exit("독액 지하실", tracker.step(None))
    assert not tracker.visited_zones


def test_exact_target_overrides_visits():
    profile = matcher.build_goal_profile("밀림 유적", "독액 지하실 찾기", ["독액 지하실", "오물의 정점"])
    assert profile["goalSummary"] == "독액 지하실"
    assert not matcher._destination("이자그지다으로 이동하기")
    assert not matcher._destination("부족의 복수")
    assert not matcher.canonical_exit("아자크 습지대", profile)


def test_native_confirmation_and_noise(tmp_path, monkeypatch):
    frame = np.zeros((520, 960, 3), np.uint8)
    native = np.zeros((208, 576, 3), np.uint8)
    monkeypatch.setattr(matcher.cv2, "imread", lambda *_: native)
    noise = "이자그지다으로 이동하기"
    reading = [QUEST]

    def worker(action, args, **kwargs):
        x, y, w, h, *_ = args["portalRoi"]
        assert action == "screenshot" and w <= 288 and h <= 104
        return dict(ok=True, path="test")

    tracker = matcher.QuestGoalTracker(tmp_path / "missing", ocr_fn=lambda img: [
        dict(text=reading[0] if img is native else noise, y=90)])
    tracker.portal_worker = worker
    tracker._apply_zone_update("밀림 유적", None)
    for now in (1, 4, 7, 10):
        goal = tracker.step(frame, now=now, sync_ocr=True)
        if now >= 4:
            assert goal["questObjective"] == QUEST
            assert allowed_exit("들끓는 불모지", goal)
            reading[0] = noise
    tracker._apply_zone_update("들끓는 불모지", None)
    assert allowed_exit("아자크 습지대", tracker.step(None))
