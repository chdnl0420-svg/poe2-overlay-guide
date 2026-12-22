from pathlib import Path
from unittest.mock import patch
from play_runtime.skill_bar import movement_bindings
from play_runtime import poe2_local_reflex_bot as bot

INI = """[GENERAL]
last_selected_KBM_input_mode=wasd
user_input_mode=wasd
[WASD_ACTION_KEYS]
move_up=87
move_left=65
move_down=83
move_right=68
"""


def test_selected_bindings():
    assert movement_bindings(INI) == ("wasd", dict(up="W", left="A", down="S", right="D"))
    assert movement_bindings(INI.replace("wasd", "mouse")) == ("mouse", {})
    for bad in ("", INI.replace("87", "27"), INI.replace("87", "65"),
                INI.replace("wasd", "mouse", 1), INI.replace("WASD_ACTION_KEYS", "ACTION_KEYS"),
                INI + "move_up=87"):
        assert movement_bindings(bad) == ("unsupported", {})


def test_pulse():
    with patch.object(bot, "call_worker", return_value={"ok": True}) as worker, patch.object(bot, "log_event"):
        assert not bot._walk_pulse((20,20), (20,20))["ok"]
        worker.assert_not_called()
        for point, direction in [((30,10),"up+right"), ((10,21),"left"), ((20,30),"down")]:
            assert bot._walk_pulse((20,20), point)["ok"]
            name, data = worker.call_args.args
            assert name == "walk_pulse" and data["direction"] == direction
            assert 100 <= data["holdMs"] <= 180 and "keys" not in data


def test_worker_guard():
    src = Path(bot.__file__).with_name("game_worker.ps1").read_text(encoding="utf-8-sig")
    block = src.split("'walk_pulse' {", 1)[1].split("'press_key' {", 1)[0]
    assert "Get-WalkCombo" in block and "PressKeys($combo" in block
    assert "$p.keys" not in block and "ReleaseIce" not in block
    assert "'walk_pulse'" in src.split("$MUTATING_ACTIONS =")[1].splitlines()[0]
