from types import SimpleNamespace

import numpy as np
import pytest

from play_runtime import vision_actions
from play_runtime import vision_session as session
from play_runtime.vision_score_scene import Option, Scene


def _make_inventory_grid_only_frame():
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    cols = [round(668 + i * (941 - 668) / 12.0) for i in range(13)]
    rows = [round(320 + i * (458 - 320) / 5.0) for i in range(6)]
    frame[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] = (14, 16, 20)
    for cx in cols:
        frame[rows[0]:rows[-1] + 1, cx] = (92, 92, 98)
    for ry in rows:
        frame[ry, cols[0]:cols[-1] + 1] = (92, 92, 98)
    frame[25:125, 680:955] = (18, 20, 24)
    return frame


def _make_destroy_modal_frame():
    frame = np.full((576, 960, 3), 40, dtype=np.uint8)
    frame[257:320, 368:592] = (16, 16, 18)
    frame[257, 368:592] = (95, 88, 72)
    for x0, x1 in ((383, 445), (514, 576)):
        frame[289:309, x0:x1] = (24, 24, 28)
        frame[289, x0:x1] = (120, 105, 76)
        frame[308, x0:x1] = (120, 105, 76)
        frame[289:309, x0] = (120, 105, 76)
        frame[289:309, x1 - 1] = (120, 105, 76)
    return frame


def _make_lower_modal_frame():
    frame = np.full((576, 960, 3), 42, dtype=np.uint8)
    frame[185:395, 310:705] = (18, 18, 22)
    frame[185, 310:705] = (95, 88, 72)
    for x0, x1 in ((385, 460), (498, 570)):
        frame[368:385, x0:x1] = (24, 24, 28)
        frame[368, x0:x1] = (120, 105, 76)
        frame[384, x0:x1] = (120, 105, 76)
        frame[368:385, x0] = (120, 105, 76)
        frame[368:385, x1 - 1] = (120, 105, 76)
    return frame


def test_v11514_equipped_danger_zone_stays_blocked_when_tooltip_covers_header():
    frame = _make_inventory_grid_only_frame()
    bot = SimpleNamespace()
    with pytest.raises(session._Stop) as exc:
        session._clear_aim(bot, frame, (750, 220))
    assert exc.value.code == "equipped_danger_zone_blocked"

    shot = {"client": (0, 0, 960, 576)}
    pt, reason, _ = vision_actions._resolve_point(
        {"keys": ["mouse_right"], "cursor": [750 / 960.0, 220 / 576.0], "confidence": 0.9},
        shot,
        frame,
    )
    assert pt is None
    assert reason == "equipped_danger_zone_blocked"


def test_v11514_destroy_confirm_blocks_destroy_button_allows_cancel_and_ignores_other_modals():
    frame = _make_destroy_modal_frame()
    bot = SimpleNamespace()
    shot = {"client": (0, 0, 960, 576)}

    for dx, dy in ((540, 309), (580, 309), (545, 299)):
        with pytest.raises(session._Stop) as exc:
            session._score_aim_safe(bot, frame, (dx, dy))
        assert exc.value.code == "destroy_confirm_blocked"

        pt, reason, _ = vision_actions._resolve_point(
            {"keys": ["mouse_right"], "cursor": [dx / 960.0, dy / 576.0], "confidence": 0.9},
            shot,
            frame,
        )
        assert pt is None
        assert reason == "destroy_confirm_blocked"

    for cx, cy in ((414, 299), (420, 309)):
        assert session._score_aim_safe(bot, frame, (cx, cy)) == (True, "")

    lower_modal = _make_lower_modal_frame()
    assert session._score_aim_safe(bot, lower_modal, (540, 309)) == (True, "")
    assert session._score_aim_safe(bot, lower_modal, (580, 309)) == (True, "")

    neutral = np.full((576, 960, 3), 36, dtype=np.uint8)
    assert session._score_aim_safe(bot, neutral, (540, 309)) == (True, "")
    assert session._score_aim_safe(bot, neutral, (580, 309)) == (True, "")


def test_v11514_click_and_transfer_enforced_by_allow_and_nonfatal_veto():
    assert "equipped_danger_zone_blocked" in session._PER_ACTION_VETO_CODES
    assert "destroy_confirm_blocked" in session._PER_ACTION_VETO_CODES

    inv_frame = _make_inventory_grid_only_frame()
    destroy_frame = _make_destroy_modal_frame()
    bot = SimpleNamespace()
    shot = {"client": (0, 0, 960, 576)}
    actions = SimpleNamespace(holding=False)
    released = []
    dispatched = []

    def send(command, params):
        dispatched.append((command, params))
        return {"ok": True}

    for frame, kind, pt, expected_code in (
        (inv_frame, "click", (750, 220), "equipped_danger_zone_blocked"),
        (inv_frame, "transfer", (750, 220), "equipped_danger_zone_blocked"),
        (destroy_frame, "click", (540, 309), "destroy_confirm_blocked"),
        (destroy_frame, "transfer", (580, 309), "destroy_confirm_blocked"),
    ):
        choice = Option(kind, point=pt)
        selected = SimpleNamespace(action=choice, screen="hideout")
        with pytest.raises(session._Stop) as exc:
            session._run_score_ui_choice(
                choice,
                selected,
                shot,
                lambda: Scene("hideout", ()),
                send,
                lambda _f=frame, _c=choice: session._score_aim_safe(bot, _f, _c.point)[0],
                actions,
                lambda: released.append("released"),
            )
        assert exc.value.code == expected_code
        assert exc.value.code in session._PER_ACTION_VETO_CODES
    assert dispatched == []

    denied = session._run_score_ui_choice(
        Option("click", point=(420, 309)),
        SimpleNamespace(action=Option("click", point=(420, 309)), screen="hideout"),
        shot,
        lambda: Scene("hideout", ()),
        send,
        lambda: False,
        actions,
        lambda: released.append("released"),
    )
    assert denied is False
    assert dispatched == []

    cancel_choice = Option("click", point=(420, 309))
    allowed = session._run_score_ui_choice(
        cancel_choice,
        SimpleNamespace(action=cancel_choice, screen="hideout"),
        shot,
        lambda: Scene("hideout", ()),
        send,
        lambda: session._score_aim_safe(bot, destroy_frame, cancel_choice.point)[0],
        actions,
        lambda: released.append("released"),
    )
    assert allowed is True
    assert [cmd for cmd, _ in dispatched] == ["mouse_curve", "click"]
    assert dispatched[-1][1]["x"] == 420 and dispatched[-1][1]["y"] == 309
