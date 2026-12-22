import unittest

from play_runtime import demo_recording, input_settings, skill_bar


MOUSE = "mouse_and_keyboard"


def settings(selected, mode):
    return (f"[GENERAL]\nlast_selected_KBM_input_mode={selected}\n"
            f"user_input_mode={mode}\n")


class MouseModeRecordingTests(unittest.TestCase):
    def test_mouse_and_keyboard(self):
        text = settings(MOUSE, MOUSE)
        self.assertEqual(input_settings.mode_of(text), "mouse")
        self.assertEqual(skill_bar.movement_bindings(text), ("mouse", {}))
        keys = demo_recording._bindings(text)
        self.assertEqual(keys[1], "mouse_left")
        self.assertEqual(keys[2], "mouse_right")

    def test_unknown_and_mixed_modes_rejected(self):
        for selected, mode in (("unknown", "unknown"), (MOUSE, "wasd"), ("wasd", MOUSE)):
            with self.subTest(selected=selected, mode=mode):
                text = settings(selected, mode)
                self.assertIsNone(input_settings.mode_of(text))
                self.assertEqual(skill_bar.movement_bindings(text), ("unsupported", {}))
                with self.assertRaises(demo_recording._End) as raised:
                    demo_recording._bindings(text)
                self.assertIs(type(raised.exception), demo_recording._End)
                self.assertEqual(raised.exception.args, ("bindings",))
