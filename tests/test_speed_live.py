from play_runtime.demo_speed import SpeedTimers


STAMP = "2026/12/22 23:57:58 1235796703 2caa05ff "
INFO = STAMP + "[INFO Client 28312] "
GENERATE = 'Generating level 38 area "G3_10" with seed 4038246425'
TRANSITION = (
    STAMP + "[DEBUG Client 28312] " + GENERATE,
    INFO + "[SCENE] Set Source [(null)]",
    INFO + "[SCENE] Set Source [혼돈의 시련]",
    INFO + "[LOADING SCREEN] (혼돈의 시련) Duration = 1.21877 seconds",
)


def test_live_map_transition(tmp_path):
    timers = SpeedTimers(tmp_path)
    for second, line in enumerate(TRANSITION, 10):
        timers.live(line, {"recorded_seconds": second})
        if second == 11:
            assert timers.zone is None
    assert timers.instance == ("G3_10", "4038246425")
    assert timers.zone == "혼돈의 시련"
    assert timers.elapsed("map", {"recorded_seconds": 15}) == 5


def test_chat_cannot_trigger_transition(tmp_path):
    timers = SpeedTimers(tmp_path)
    for line in TRANSITION:
        timers.live(INFO + "#Player: " + line, {})
    timers.live(INFO + "#Player: " + GENERATE, {})
    assert timers.instance is timers.zone is None
    assert not timers.active


def test_manual_map_survives_transition(tmp_path):
    timers = SpeedTimers(tmp_path)
    timers.start("map", {"recorded_seconds": 2})
    for line in TRANSITION:
        timers.live(line, {"recorded_seconds": 10})
    assert timers.active["map"] == (2, None)
