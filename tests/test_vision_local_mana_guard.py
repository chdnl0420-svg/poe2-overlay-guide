import cv2
import numpy as np
import pytest

from play_runtime import vision_local_judge as judge
from play_runtime.vision_feedback import Feedback


def frame(top=480):
    image = np.zeros((576, 960, 3), np.uint8)
    image[top:549, 40:85, 2] = 220
    return image


def masked(image):
    return cv2.imdecode(np.frombuffer(Feedback._jpeg(image), np.uint8), cv2.IMREAD_COLOR)


def evaluate(before, after, action):
    row = dict(segment=0, t=5.0, actions=[action], cursor=[0.5, 0.5])
    if action == "idle_evade":
        row.update(actions=[], cursor=None, opportunity=action)
    return judge.judge_pair_local(before, after, row, {})


@pytest.mark.parametrize("action", ["dodge", "move_up", "idle_evade"])
def test_masked_mana_drop(action):
    before = frame()
    before[494:549, 869:922, 0] = 255
    result = evaluate(masked(before), masked(frame(520)), action)
    assert result["outcome"] == "unknown"
    assert result["reward"] is None


@pytest.mark.parametrize("hide", [True, False])
def test_motion_without_threat(hide):
    before, after = frame(), frame()
    after[96:448, 448:704] = 80
    if hide:
        before, after = masked(before), masked(after)
    assert evaluate(before, after, "dodge")["outcome"] == "unknown"


def test_visible_life_loss():
    assert evaluate(frame(), frame(520), "dodge")["reward"] < 0
    assert evaluate(frame(), masked(frame()), "dodge")["reward"] is None


def test_death_with_mask(monkeypatch):
    monkeypatch.setattr(judge, "_death_detected", lambda image: True)
    result = evaluate(masked(frame()), masked(frame()), "dodge")
    assert result["strength"] == 3
    assert result["reward"] < 0
