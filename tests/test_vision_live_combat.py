from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from play_runtime.vision_score_run import ScoreRun
from play_runtime.vision_score_scene import Option, Scene


@pytest.mark.parametrize("vote,expected", [(None, .2), (.7, .7), (-.3, -.3)])
def test_confirmed_pair_resolves_original_attack_only_once(tmp_path, vote, expected):
    run = ScoreRun(tmp_path, SimpleNamespace(encode=lambda frame: np.zeros(96)), "live")
    rows = []
    def submit(key, kind, before, after):
        assert kind == "attack" and before[300,500,0] == 20 and after[300,500,0] == 40
        rows.append((key, vote))
        return True
    run.combat_judge = SimpleNamespace(submit=submit, collect=lambda: [rows.pop()] if rows else [], close=lambda: None)
    frame = np.full((576,960,3), 20, np.uint8)
    run.reader.bind(frame, frame)
    scene = Scene("field", life=1., bars=((447,329,61),))
    offer = run.offer(frame, scene=scene, captured=1., zone="Map:10", kind="combat", atlas=True,
                      deaths=0, bound=("mouse_right", "move_up"))
    run.proposal = replace(offer, action=Option("play", ("move_up", "mouse_right"), (447,353)))
    run.ack(run.proposal, True, 1.1)
    run.observed_hit = (61, 40)
    run._matched_hit = True
    run.exploration.verified, run.exploration.shift = 2, 8j
    run._field_frame = np.full_like(frame, 40)
    run.combat_reward("damage", .2, 1.4)
    assert not run.rewards["damage"] and len(rows) == 1
    run._collect_combat()
    assert run.rewards["damage"] == pytest.approx(expected)
    assert bool(run.rewards["moving_hit"]) == (expected > 0)
    recorded = dict(run.rewards)
    run._collect_combat()
    assert dict(run.rewards) == recorded
    run.close()


@pytest.mark.parametrize("focus,skill,aimed,expected", [
    (("rare_focus",), "Ice_Shot", True, "rare_hit"),
    (("frozen_focus",), "Snipe", True, "frozen_snipe"),
    (("frozen_focus",), "Ice_Shot", True, None),
    (("rare_focus", "frozen_focus"), "Snipe", False, None)])
def test_focus_and_stronger_hit_require_verified_target_damage(tmp_path, focus, skill, aimed, expected):
    run = ScoreRun(tmp_path, SimpleNamespace(encode=lambda frame: np.zeros(96)), "focus")
    scene = Scene("field", life=1., bars=((447,329,61),))
    offer = run.offer(np.zeros((576,960,3),np.uint8), scene=scene, captured=1., zone="Map:10",
                      kind="combat", atlas=True, deaths=0, bound=("mouse_right",))
    run.proposal = replace(offer, action=Option("play", ("mouse_right",), (447,353) if aimed else (600,300)),
                           signals=focus)
    object.__setattr__(run.proposal, "skill_name", skill)
    run.ack(run.proposal, True, 1.1)
    assert not run.rewards
    run.observed_hit = (61,20)
    run._matched_hit = True
    run.combat_reward("damage", .4, 1.3)
    assert run.rewards["heavy_hit"] > 0 and not run.rewards["moving_hit"]
    assert {key for key in ("rare_hit", "frozen_snipe") if run.rewards[key]} == ({expected} if expected else set())
    previous = dict(run.rewards)
    run.combat_reward("damage", .4, 1.4)
    assert dict(run.rewards) == previous
    run.close()


def test_two_consecutive_attacks_keep_separate_replay_credit(tmp_path):
    import json
    run = ScoreRun(tmp_path, SimpleNamespace(encode=lambda frame: np.zeros(96)), "two")
    replies, sent = [], []
    def submit(key, *_):
        sent.append(key)
        return True
    run.combat_judge = SimpleNamespace(submit=submit, collect=lambda: [replies.pop()] if replies else [],
                                       close=lambda: None)
    def take(t, value, width):
        frame = np.full((576,960,3), value, np.uint8)
        run.reader.bind(frame, frame)
        return run.offer(frame, scene=Scene("field", life=1., bars=((447,329,width),)), captured=t,
                         zone="Map:10", kind="combat", atlas=True, deaths=0, bound=("mouse_right",))
    def shoot(t, value, width):
        run.proposal = replace(take(t, value, width), action=Option("play", ("mouse_right",), (447,353)))
        run.ack(run.proposal, True, t+.1)
    shoot(1., 20, 60)
    take(1.3, 30, 36)
    shoot(1.9, 41, 35)
    assert len(sent) == 1
    take(2.2, 54, 21)
    take(2.5, 66, 20)
    take(2.8, 68, 20)
    local_damage = .65*(35-21)/70.
    assert run.totals["damage"] == pytest.approx(local_damage)
    replies.append((sent[0], .7))
    run._collect_combat()
    run._collect_combat()
    assert run.totals["damage"] == pytest.approx(.7+local_damage)
    rows = [json.loads(line) for line in run.log_path.read_text().splitlines()]
    delayed = [r for r in rows if r.get("damage_judge") == "openai"]
    assert len(delayed) == 1 and delayed[0]["captured"] == 1. and delayed[0]["hit_widths"] == [60,36]
    run.close()
