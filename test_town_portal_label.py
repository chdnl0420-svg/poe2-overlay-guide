import unittest
from unittest.mock import patch

import cv2
import numpy as np

from play_runtime.panels import read_portal


class FakeOcr:
    def __init__(self, caption, width=0, scales=(3,)):
        self.scales = scales
        self.caption = caption
        self.width = width

    def recognize_bgr(self, crop, *, upscale):
        if crop.shape[1] < self.width or upscale not in self.scales:
            return []
        return [{"text": self.caption}]


class TownPortalLabelTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((576, 960, 3), np.uint8)
        cv2.ellipse(self.frame, (340, 260), (45, 60), 0, 0, 360, (255, 120, 0), 4)

    def test_wide_town_caption_on_ring(self):
        for caption in ("지구 라트 [야영지]", "클리어펠 야영지", "아르듀라 카라반", "킹스마치"):
            with self.subTest(caption=caption):
                point = read_portal(self.frame, "enter_portal", "밀림 유적", FakeOcr(caption, 80))
                self.assertIsNotNone(point)
                self.assertLess(point[1], 200)

    def test_repeated_initial_error_requires_two_scales_on_ring(self):
        caption = "지구라드 야영지"
        repeated = FakeOcr(caption, 80, (4, 3))
        self.assertIsNotNone(read_portal(self.frame, "enter_portal", "밀림 유적", repeated))
        self.assertIsNone(read_portal(self.frame, "enter_portal", "밀림 유적", FakeOcr(caption)))
        self.assertIsNone(read_portal(np.zeros_like(self.frame), "enter_portal", "밀림 유적", repeated))
        self.assertIsNone(read_portal(self.frame, "enter_portal", "지구라트 야영지", repeated))

    def test_repeated_other_errors_fail(self):
        for caption in ("지구라더 야영지", "지구라득 야영지", "지구라크 야영지",
                        "지구라드 야영", "지구라드 야영지 찾기", "지구러드 야영지"):
            with self.subTest(caption=caption):
                ocr = FakeOcr(caption, 80, (4, 5, 3))
                self.assertIsNone(read_portal(self.frame, "enter_portal", "밀림 유적", ocr))

    @patch("play_runtime.poe2_quest_goal_matcher._load_zone_catalog")
    def test_ambiguous_and_short_town_corrections_fail(self, catalog):
        catalog.return_value = {
            name: {"name_ko": name, "is_town": True}
            for name in ("타다야영지", "다타야영지", "타야영지")
        }
        for caption in ("다다야영지", "다야영지"):
            with self.subTest(caption=caption):
                ocr = FakeOcr(caption, 80, (4, 5))
                self.assertIsNone(read_portal(self.frame, "enter_portal", "밀림 유적", ocr))

    def test_transition_without_ring(self):
        frame = np.zeros_like(self.frame)
        cv2.rectangle(frame, (300, 180), (380, 192), (220, 220, 220), -1)
        self.assertIsNone(read_portal(frame, "enter_portal", "밀림 유적", FakeOcr("지구라트 야영지")))

    def test_reject_unrelated_text_even_near_ring(self):
        for caption in ("밀림 유적", "지구라트", "진주 반지", "지구라트 야영지 찾기", "거점", "체크포인트"):
            with self.subTest(caption=caption):
                self.assertIsNone(read_portal(self.frame, "enter_portal", "밀림 유적", FakeOcr(caption)))

    def test_return_requires_origin(self):
        self.assertIsNone(read_portal(self.frame, "return", "밀림 유적", FakeOcr("지구라트 야영지")))
        self.assertIsNotNone(read_portal(self.frame, "return", "밀림 유적", FakeOcr("밀림유적")))
        self.assertIsNotNone(read_portal(self.frame, "enter_portal", "밀림 유적", FakeOcr("마을 포탈")))
