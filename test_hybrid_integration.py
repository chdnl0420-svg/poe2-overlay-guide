from unittest.mock import Mock, patch

from play_runtime import poe2_local_reflex_bot as bot


def test_match_only_breaks_ties():
    hp = dict(kind="hp_bar")
    motion = dict(kind="motion")
    match = dict(motion, aiMatch=True)
    assert bot._hybrid_order([hp, motion, match]) == [hp, match, motion]


def test_probe_requires_red_outline():
    with patch.object(bot, "_map_point", return_value=True):
        box = bot._hybrid_hint(None, None, [(320, 200)])
    assert box["mapTemplate"] and box["aiOnly"] and not box.get("outlineVerified")
    with patch.object(bot, "red_outline", return_value=False):
        assert not bot._hover_outline_matches(None, (320, 200), box)


def test_feedback_requires_actual_hover_result():
    detector = Mock()
    stats = dict(aiHoverAccepted=0, aiHoverRejected=0)
    box = dict(aiOnly=True, aimX=320, aimY=200)
    for reply in [dict(ok=True), dict(error="INPUT_CANCELLED")]:
        bot._hybrid_feedback(detector, stats, box, reply)
    detector.feedback.assert_not_called()
    bot._hybrid_feedback(detector, stats, box, dict(error="NO_HOVER_OUTLINE"))
    detector.feedback.assert_called_once_with((320, 200), False)
    bot._hybrid_feedback(detector, stats, dict(box, aiFresh=True), dict(ok=True))
    detector.feedback.assert_called_with((320, 200), True)
    assert stats == dict(aiHoverAccepted=1, aiHoverRejected=1)
