import cv2
import numpy as np

from play_runtime import poe2_local_reflex_bot as bot


def test_fragmented_waypoint_with_washed_out_core():
    frame = np.zeros((576, 960, 3), np.uint8)
    center = (490, 324)
    assert not bot.waypoint_destination(frame, center)
    # At 960x576 the washed-out disk spans roughly 100x74 pixels,
    # with a dark interruption about 26x12 pixels across the middle.
    cv2.ellipse(frame, center, (50, 37), 0, 0, 360, (255, 245, 235), -1)
    cv2.rectangle(frame, (478, 317), (503, 328), (90, 85, 80), -1)
    assert not bot.waypoint_destination(frame, center)
    # Blue survives in broad patches on the left and thinner fragments above.
    for start, end, thickness in ((171, 192, 14), (217, 229, 12),
                                  (248, 258, 4), (270, 281, 4), (294, 302, 3)):
        cv2.ellipse(frame, center, (39, 36), 0, start, end, (250, 210, 145), thickness)
    assert bot.waypoint_destination(frame, (490, 302))
    assert bot.waypoint_destination(frame, center)
    assert not bot.waypoint_destination(frame, (550, 300))
