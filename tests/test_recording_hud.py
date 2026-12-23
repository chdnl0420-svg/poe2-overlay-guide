import unittest
from unittest.mock import patch

import cv2
import numpy as np

from play_runtime import demo_recording as demo, game_frames


class RecordingHudTests(unittest.TestCase):
    window = (-100, 20, 2582, 1550)
    client = (-89, 65, 2560, 1494)
    shot = dict(cropX=-100, cropY=20, cropWidth=2582, cropHeight=1550,
                cursorX=1191, cursorY=812)

    def test_native_client_preserves_thin_lines_and_cursor(self):
        buffer = np.zeros((1550, 2582, 4), np.uint8)
        buffer[45:-11, 11:-11:3, 1] = 255
        expected = cv2.resize(buffer[45:-11, 11:-11, :3], (960, 576))
        default = game_frames._pixels(7, self.window, buffer)
        self.assertEqual(default.shape, (576, 960, 3))
        native = game_frames._pixels(7, self.window, buffer, native=True)
        buffer.fill(0)
        frame, cursor = demo._crop(self.shot, native, self.client, native=True)
        np.testing.assert_array_equal(frame, expected)
        self.assertEqual(cursor, [.5, .5])

    def test_legacy_scaled_crop_uses_inner_pixel_bounds(self):
        image = np.arange(576 * 960 * 3, dtype=np.uint8).reshape(576, 960, 3)
        frame, cursor = demo._crop(self.shot, image, self.client)
        np.testing.assert_array_equal(frame, cv2.resize(image[17:571, 5:955], (960, 576)))
        self.assertEqual(cursor, [.5, .5])

    def test_recording_rejects_scaled_or_out_of_bounds_frame(self):
        with self.assertRaises(demo._End):
            demo._crop(self.shot, np.zeros((576, 960, 3), np.uint8), self.client, native=True)
        with self.assertRaises(demo._End):
            demo._crop(self.shot, np.zeros((1550, 2582, 3), np.uint8),
                       (-89, 65, 2572, 1494), native=True)

    def test_native_still_verifies_extended_bounds(self):
        buffer = np.zeros((1494, 2560, 4), np.uint8)
        with patch.object(game_frames, "_bounds", return_value=(-101, 65, 2560, 1494)):
            with self.assertRaises(ValueError):
                game_frames._pixels(7, self.window, buffer, native=True)
