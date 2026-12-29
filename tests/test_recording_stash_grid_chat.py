import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from play_runtime import demo_recording as demo


def _draw_close_x(frame, x, y):
    patch = frame[y - 6:y + 7, x - 6:x + 7]
    patch[:, :, 0] = 20
    patch[:, :, 1] = 40
    patch[:, :, 2] = 170


def _draw_panel_hud(frame):
    frame[457:, :124:2] = (0, 0, 255)
    frame[457:, 1:124:2] = 0
    frame[-20::2, 307:652] = 180
    frame[-19::2, 307:652] = 20


def _make_stash_grid_frame(
    y_phase=80,
    x_phase=13,
    top_rows_visible=4,
    vertical_indices=(1, 2, 4, 7, 9, 10),
    include_bottom_rim=True,
    left_close=True,
    right_close=True,
    vendor_alt_close=False,
    hud=True,
    bg=6,
    line=52,
):
    frame = np.full((576, 960, 3), bg, dtype=np.uint8)
    for k in range(top_rows_visible, 13):
        y = y_phase + 27 * k
        frame[y:y + 2, x_phase:x_phase + 324] = line
    if include_bottom_rim:
        y_end = y_phase + 324
        frame[y_end:y_end + 3, x_phase:x_phase + 324] = line
        frame[y_end + 3, x_phase:x_phase + 324] = bg
    y_start = y_phase + 27 * top_rows_visible
    y_stop = y_phase + 324
    for m in vertical_indices:
        x = x_phase + 27 * m
        frame[y_start:y_stop, x:x + 2] = line
    frame[y_start:y_stop, x_phase:x_phase + 2] = line
    frame[y_start:y_stop, x_phase + 323:x_phase + 325] = line
    if left_close:
        _draw_close_x(frame, 327, 51)
    if right_close:
        _draw_close_x(frame, 938, 51)
    if vendor_alt_close:
        _draw_close_x(frame, 475, 120)
    if hud:
        _draw_panel_hud(frame)
    return frame


class StashGridChatRecordingTests(unittest.TestCase):
    def setUp(self):
        self.bot = Mock()
        self.bot.detect_any_ui_panel_open_bgr.return_value = False
        self.bot.is_active_ingame_hud_bgr.return_value = True
        self.bot.estimate_hp_mp_ratio_bgr.return_value = (.85, .60)

    def _run_human_screen(
        self,
        frame,
        visible_panels=("inventory",),
        *,
        vendor_open_return=False,
        vendor_open_side_effect=None,
        stash_title_return=None,
        stash_title_side_effect=None,
        selected_tab_return=("창고", 110),
        selected_tab_side_effect=None,
        death=False,
        pause_menu=False,
    ):
        vendor_kwargs = (
            {"side_effect": vendor_open_side_effect}
            if vendor_open_side_effect is not None
            else {"return_value": vendor_open_return}
        )
        title_kwargs = (
            {"side_effect": stash_title_side_effect}
            if stash_title_side_effect is not None
            else {"return_value": stash_title_return}
        )
        tab_kwargs = (
            {"side_effect": selected_tab_side_effect}
            if selected_tab_side_effect is not None
            else {"return_value": selected_tab_return}
        )
        with patch("ui_header_detector.detect_ui_headers") as headers, \
                patch("play_runtime.vision_io_core.death_banner", return_value=death), \
                patch.object(demo, "_pause_menu", return_value=pause_menu), \
                patch("play_runtime.inventory.vendor_open", **vendor_kwargs), \
                patch("play_runtime.panels.stash_title", **title_kwargs), \
                patch("play_runtime.inventory.selected_tab", **tab_kwargs):
            headers.return_value.visible_panels = set(visible_panels)
            return demo._human_screen(self.bot, frame)

    def _assert_chat_blocked(self, frame, **kwargs):
        with patch("ui_header_detector.detect_ui_headers") as headers, \
                patch("play_runtime.vision_io_core.death_banner", return_value=kwargs.get("death", False)), \
                patch.object(demo, "_pause_menu", return_value=kwargs.get("pause_menu", False)), \
                patch("play_runtime.inventory.vendor_open", **({"side_effect": kwargs["vendor_open_side_effect"]} if "vendor_open_side_effect" in kwargs else {"return_value": kwargs.get("vendor_open_return", False)})), \
                patch("play_runtime.panels.stash_title", **({"side_effect": kwargs["stash_title_side_effect"]} if "stash_title_side_effect" in kwargs else {"return_value": kwargs.get("stash_title_return", None)})), \
                patch("play_runtime.inventory.selected_tab", **({"side_effect": kwargs["selected_tab_side_effect"]} if "selected_tab_side_effect" in kwargs else {"return_value": kwargs.get("selected_tab_return", ("창고", 110))})):
            panels = set(kwargs.get("visible_panels", ("inventory",)))
            headers.return_value.visible_panels = panels
            self.assertFalse(demo._stash_grid_chat_override(frame, panels))

    def test_verified_personal_stash_with_inventory_header_and_selected_tab_passes(self):
        frame = _make_stash_grid_frame()
        self.assertTrue(demo._chat(frame))
        with patch("play_runtime.inventory.vendor_open", return_value=False), \
                patch("play_runtime.panels.stash_title", return_value=None), \
                patch("play_runtime.inventory.selected_tab", return_value=("창고", 110)):
            self.assertTrue(demo._stash_grid_chat_override(frame, {"inventory"}))
        result = self._run_human_screen(
            frame,
            visible_panels=("inventory",),
            vendor_open_return=False,
            stash_title_return=None,
            selected_tab_return=("창고", 110),
        )
        self.assertEqual(result, ["inventory"])

    def test_verified_personal_stash_with_both_headers_passes_without_tab_rail(self):
        frame = _make_stash_grid_frame(y_phase=82, x_phase=13, include_bottom_rim=False)
        self.assertTrue(demo._chat(frame))
        with patch("play_runtime.inventory.vendor_open", return_value=False), \
                patch("play_runtime.panels.stash_title", return_value="stash"), \
                patch("play_runtime.inventory.selected_tab", return_value=None):
            self.assertTrue(demo._stash_grid_chat_override(frame, {"inventory", "stash"}))
        result = self._run_human_screen(
            frame,
            visible_panels=("inventory", "stash"),
            vendor_open_return=False,
            stash_title_return="stash",
            selected_tab_return=None,
        )
        self.assertEqual(result, ["inventory", "stash"])

    def test_verified_stash_with_sparse_stored_items_still_passes(self):
        frame = _make_stash_grid_frame()
        frame[82:180, 16:300] = 95
        frame[327:347, 17:38] = 120
        frame[354:374, 150:172] = 110
        self.assertTrue(demo._chat(frame))
        result = self._run_human_screen(frame, visible_panels=("inventory",))
        self.assertEqual(result, ["inventory"])

    def test_global_chat_and_check_screen_remain_strict_on_stash_grid(self):
        frame = _make_stash_grid_frame()
        self.assertTrue(demo._chat(frame))
        with patch("ui_header_detector.detect_ui_headers") as headers, \
                patch("play_runtime.vision_io_core.death_banner", return_value=False):
            headers.return_value.visible_panels = set()
            with self.assertRaisesRegex(demo._End, "unsafe_screen"):
                demo._check_screen(self.bot, frame)

    def test_future_ui_mask_still_blacks_entire_chat_region_before_storage(self):
        frame = _make_stash_grid_frame()
        with tempfile.TemporaryDirectory() as tmp:
            ui = demo._FutureUI(Path(tmp))
            ui.sample(self.bot, frame, 1.0, [.8, .7], ["mouse_left"], True, ["inventory"], Mock())
            rows = [
                json.loads(line)
                for line in (ui.folder / "manifest.jsonl").read_text(encoding="utf8").splitlines()
            ]
            self.assertEqual(len(rows), 1)
            saved = cv2.imdecode(np.fromfile(ui.folder / rows[0]["frame"], np.uint8), 1)
            self.assertEqual(saved.shape, (576, 960, 3))

    def test_chat_box_below_stash_grid_is_vetoed(self):
        frame = _make_stash_grid_frame()
        frame[420:442, 16:390] = 45
        frame[425:436, 40:180:3] = 200
        self._assert_chat_blocked(frame)

    def test_dim_entry_exit_chat_input_box_is_vetoed(self):
        frame = _make_stash_grid_frame(bg=20, line=68)
        frame[420:440, 16:390] = 8
        self._assert_chat_blocked(frame)

        aligned_dim = _make_stash_grid_frame(y_phase=82, x_phase=13, bg=20, line=68, include_bottom_rim=False)
        aligned_dim[381:406, 16:348] = 8
        self._assert_chat_blocked(aligned_dim, visible_panels=("inventory", "stash"), stash_title_return="stash")

        upper_dim = _make_stash_grid_frame(bg=20, line=68)
        upper_dim[300:320, 16:348] = 12
        self._assert_chat_blocked(upper_dim)

    def test_new_independent_horizontal_border_off_grid_is_vetoed(self):
        frame = _make_stash_grid_frame()
        frame[336:338, 16:348] = 60
        self._assert_chat_blocked(frame)

        moderate = _make_stash_grid_frame()
        moderate[363:365, 16:348] = 20
        self._assert_chat_blocked(moderate)

    def test_over_grid_opaque_chat_box_aligned_to_gridlines_is_vetoed(self):
        frame = _make_stash_grid_frame()
        frame[324:350, 16:336] = 6
        frame[332:342, 36:210:3] = 190
        self._assert_chat_blocked(frame)

    def test_over_grid_borderless_dark_strip_inside_band_is_vetoed(self):
        frame = _make_stash_grid_frame()
        frame[332:344, 16:336] = 6
        self._assert_chat_blocked(frame)

    def test_over_grid_translucent_bright_chat_box_is_vetoed(self):
        frame = _make_stash_grid_frame()
        band = frame[325:350, 16:336].astype(np.float32)
        frame[325:350, 16:336] = np.clip(band * .65 + 120 * .35, 0, 255).astype(np.uint8)
        self._assert_chat_blocked(frame)

    def test_chat_border_extending_past_stash_right_edge_is_vetoed(self):
        frame = _make_stash_grid_frame()
        frame[350:352, 16:385] = 65
        self._assert_chat_blocked(frame)

    def test_horizontal_stripes_without_periodic_vertical_columns_are_vetoed(self):
        frame = _make_stash_grid_frame(vertical_indices=())
        self._assert_chat_blocked(frame)

        off_lattice = _make_stash_grid_frame()
        for col in (52, 81, 108, 137, 163, 190, 217, 243):
            off_lattice[188:404, col:col + 2] = 60
        self._assert_chat_blocked(off_lattice)

    def test_grid_only_inside_chat_roi_without_upper_stash_rows_is_vetoed(self):
        frame = _make_stash_grid_frame(top_rows_visible=8)
        self._assert_chat_blocked(frame)

    def test_vendor_open_or_vendor_error_never_relaxes_chat_veto(self):
        frame = _make_stash_grid_frame()
        self._assert_chat_blocked(frame, vendor_open_return=True)
        self._assert_chat_blocked(frame, vendor_open_side_effect=RuntimeError("ocr down"))
        alt_vendor = _make_stash_grid_frame(vendor_alt_close=True)
        self._assert_chat_blocked(alt_vendor, vendor_open_return=False)

    def test_guild_stash_and_unsupported_panels_are_vetoed(self):
        frame = _make_stash_grid_frame()
        self._assert_chat_blocked(
            frame,
            visible_panels=("inventory", "stash"),
            stash_title_return="guild_stash",
        )
        self._assert_chat_blocked(
            frame,
            visible_panels=("inventory",),
            stash_title_return="guild_stash",
        )
        self._assert_chat_blocked(
            frame,
            visible_panels=("inventory", "social"),
        )
        self._assert_chat_blocked(
            frame,
            visible_panels=("inventory", "options"),
        )

    def test_uncertain_ui_or_missing_personal_stash_proof_fails_closed(self):
        frame = _make_stash_grid_frame()
        self._assert_chat_blocked(
            frame,
            visible_panels=("inventory",),
            stash_title_return=None,
            selected_tab_return=None,
        )
        self._assert_chat_blocked(
            frame,
            visible_panels=("inventory",),
            stash_title_side_effect=RuntimeError("ocr failed"),
        )
        self._assert_chat_blocked(
            frame,
            visible_panels=("inventory",),
            selected_tab_side_effect=OSError("tab check failed"),
        )
        self._assert_chat_blocked(frame, visible_panels=())
        self._assert_chat_blocked(frame, visible_panels=("stash",))
        self._assert_chat_blocked(_make_stash_grid_frame(left_close=False))
        self._assert_chat_blocked(_make_stash_grid_frame(right_close=False))
        self._assert_chat_blocked(_make_stash_grid_frame(hud=False))

    def test_death_and_pause_menu_still_veto_verified_stash_grid(self):
        frame = _make_stash_grid_frame()
        self.assertEqual(self._run_human_screen(frame, death=True), ["inventory"])
        esc = frame.copy()
        for top in range(10, 180, 28):
            esc[118 + top:118 + top + 20, 408:552] = 44
            esc[118 + top, 408:552] = (70, 110, 145)
            esc[118 + top + 19, 408:552] = (70, 110, 145)
        with self.assertRaises(demo._End) as caught_pause:
            self._run_human_screen(esc)
        self.assertEqual(caught_pause.exception.risk_code, "pause_menu")


if __name__ == "__main__":
    unittest.main()
