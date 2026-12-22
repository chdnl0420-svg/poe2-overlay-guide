from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from play_runtime import poe2_local_reflex_bot as bot


@pytest.fixture
def scene(monkeypatch):
    worker = Mock(count=2)
    local = bot._MapTargets(worker, {})
    local.scope(dict(currentZone="Field", instanceKey="Field:1", instanceSeed=1))
    frame = np.zeros((576, 960, 3), np.uint8)
    zones = SimpleNamespace(
        forbidden=np.zeros(frame.shape[:2], np.uint8),
        waypoints=[],
        waypoint_mask=None,
    )
    for name in ("STOP_FLAG", "PAUSE_FLAG"):
        monkeypatch.setattr(bot, name, Mock(**{"exists.return_value": False}))
    monkeypatch.setattr(bot, "ground_label_at", lambda f, p: p[0] == 700)
    return local, worker, frame, zones


def test_scope_seed_loss_and_invalidation(scene):
    local, worker, *_ = scene
    for seed in (2, None):
        local.scope(dict(currentZone="Field", instanceKey="Field:1", instanceSeed=seed))
        assert worker.scope.call_args.kwargs["changed"]
    local.scope(dict(currentZone="Field"))
    assert worker.scope.call_args.kwargs["changed"]
    local.scope({}, invalid=True)
    worker.scope.assert_called_with("", "", changed=True)


def test_only_local_hints_survive(scene):
    local, worker, frame, zones = scene
    def hint(x):
        return dict(kind="motion", mapTemplate=True, x=x-15, y=220, w=30, h=70,
                    aimX=x, aimY=260, trackId=-x, damageConfirmed=True)
    zones.attack_mask = zones.forbidden.copy()
    zones.attack_mask[260, 650] = 1
    worker.candidates.return_value = [hint(x) for x in (600, 601, 480, 700, 650, -1, 300)]
    real = dict(kind="hp_bar", aimX=300, aimY=260)
    hints = local.hints(frame, zones, [real], 1)
    assert [b["aimX"] for b in hints] == [600]
    assert not hints[0].get("damageConfirmed")
    assert bot._aim_for_target(hints, zones)[1] == (600, 260)
    assert sorted([dict(kind="boss_hold"), dict(kind="motion"), *hints, real],
                  key=bot._map_priority)[:2] == [real, hints[0]]


def test_first_hp_offer_needs_same_frame_proof(scene, monkeypatch):
    local, worker, frame, zones = scene
    box = dict(kind="hp_bar", hits=1, barPixels=36)
    aim = (600, 260)
    shot = dict(cursorX=600, cursorY=260, imageWidth=960, imageHeight=576,
                cropWidth=960, cropHeight=576)
    monkeypatch.setattr(bot, "call_worker", Mock(side_effect=AssertionError))
    monkeypatch.setattr(bot, "red_outline", lambda f, p: True)
    local.observe(frame, shot, zones, box, aim, 1)
    worker.offer.assert_not_called()
    frame[30:39, 390:550, 2] = 180
    frame[31:38, 440:510:4] = 220
    worker.offer.side_effect = [True, False]
    for cursor, outline, title in [(500, True, None), (600, False, None),
                                   (600, True, ("rare", 80)), (600, True, ("boss", 90)), (600, True, None)]:
        monkeypatch.setattr(bot, "red_outline", lambda f, p: f is frame and outline)
        monkeypatch.setattr(bot, "special_bar", lambda f: title)
        local.observe(frame, dict(shot, cursorX=cursor), zones, box, aim, 1)
    local.observe(frame, shot, zones, dict(box, mapTemplate=True), aim, 1)
    local.observe(frame, shot, zones, dict(box, bossTitle=True), aim, 1)
    bot.STOP_FLAG.exists.return_value = True
    local.observe(frame, shot, zones, box, aim, 1)
    assert [c.args[2] for c in worker.offer.call_args_list] == [("rare", 80), None]
    worker.offer.assert_called_with(frame, aim, None, 1)
    assert local.stats["mapMonsterOffers"] == 1


@pytest.mark.parametrize("cursor,reason", [(500, "CURSOR_CHANGED"), (600, "NO_HOVER_OUTLINE")])
def test_template_cannot_fire_from_stale_proof(scene, monkeypatch, cursor, reason):
    local, memory, frame, zones = scene
    shot = dict(ok=True, cursorX=cursor, cursorY=260, imageWidth=960, imageHeight=576,
                cropWidth=960, cropHeight=576)
    box = dict(kind="motion", mapTemplate=True, aimX=600, aimY=260,
               damageConfirmed=True, outlineVerified=True)
    goal = dict(currentZone="Field", instanceKey="Field:1", instanceSeed=1)
    quest = Mock()
    quest.step.return_value = goal
    analysis = SimpleNamespace(map_targets=local, danger=None, patterns=[], navigation={})
    worker = Mock(side_effect=AssertionError)
    for name, value in {
        "call_worker": worker, "read_json_safe": lambda *_: {},
        "game_window_matches": lambda *_: True,
        "load_tools_state": lambda: {"auto_attack": True},
        "check_all_modules_ready": lambda *_: (True, ""),
        "smooth_move_cursor": lambda *a, **k: (600, 260),
        "capture_game_frame": lambda **k: (shot, frame, frame, ""),
        "_zones_for_frame": lambda *_: zones,
        "detect_attack_cues": lambda *_: [], "predict_attacks": lambda *_: None,
        "red_outline": lambda *_: False, "outline_center": lambda *_: (600, 260),
        "finish_pending_shot": Mock(side_effect=AssertionError),
    }.items():
        monkeypatch.setattr(bot, name, value)
    result = bot.send_frame_input(shot, frame, (600, 260), "RMB", box,
                                  bot.time.time(), goal, quest, analysis)
    assert result["error"] == reason
    worker.assert_not_called()
    memory.offer.assert_not_called()


@pytest.mark.parametrize("bar", [None, ("rare", 80)])
def test_observe_learns_from_same_frame(scene, monkeypatch, bar):
    import cv2
    from play_runtime.map_monsters import MapMonsters

    _, _, frame, zones = scene
    reader = Mock()
    reader.recognize_bgr.return_value = [{"text": "늑대"}]
    memory = MapMonsters(reader_factory=lambda: reader)
    try:
        local = bot._MapTargets(memory, {})
        local.scope(dict(currentZone="Field", instanceKey="Field:1", instanceSeed=1))
        monkeypatch.setattr(bot, "special_bar", lambda f: bar)
        monkeypatch.setattr(bot, "red_outline", lambda f, p: True)
        shot = dict(cursorX=600, cursorY=260, imageWidth=960, imageHeight=576,
                    cropWidth=960, cropHeight=576)
        frame[232:288, 576:624] = np.random.default_rng(4).integers(
            0, 255, (56, 48, 1), dtype=np.uint8)
        frame[38:43, 386:574, 2] = 160
        args = (frame, shot, zones, dict(kind="hp_bar", hits=1, barPixels=36), (600, 260))
        local.observe(*args, 1)
        assert local.stats["mapMonsterOffers"] == 0
        cv2.putText(frame, "ABC", (460, 37), 0, .35, (80, 210, 250))
        local.observe(*args, 2)
        assert local.stats["mapMonsterOffers"] == 1
        memory._pending.result(timeout=3)
        assert memory.count == 1
    finally:
        memory.close()
