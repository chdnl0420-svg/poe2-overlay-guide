import json

from play_runtime.demo_speed import SpeedTimers, speed_points
from log_watcher import LogTailWatcher, PoeLogParser


def test_points():
    assert [speed_points("map", n) for n in (0, 300, 600, 1800)] == [40, 20, 0, -40]
    assert speed_points("quest", 100) == 35.56


def test_live_only(tmp_path):
    path = tmp_path / "client.txt"
    path.write_text("Quest Started: Old\n")
    watcher = LogTailWatcher(PoeLogParser())
    lines = []
    watcher.on_live_line = lines.append
    watcher.set_path(path)
    with path.open("a") as stream:
        stream.write("Quest Started: New\n")
    watcher.poll()
    assert lines == ["Quest Started: New"]


def test_speed_records(tmp_path):
    folder = tmp_path / "sessions" / "b"
    folder.mkdir(parents=True)
    timers = SpeedTimers(tmp_path)
    state = dict(session="a", recorded_seconds=5, last_frame_t=123)
    def line(msg):
        timers.live("[INFO Client 123] " + msg, state)
    line(": Quest Started: Hidden")
    line('Generating level 4 area "G1_4" with seed 7')
    line(": You have entered Forest.")
    state.update(session="b", recorded_seconds=15, last_frame_t=999)
    for msg in ("#Joe: Quest Completed: Hidden", ": Quest Completed: Other",
                ": Waypoint unlocked", ": Boss killed", ": Map Completed: Other"):
        line(msg)
    path = folder / "speed.jsonl"
    assert not path.exists()
    for _ in range(2):
        line(": Quest Completed: Hidden")
        line(": 지도 완료: Forest")
    assert [json.loads(s) for s in path.read_text().splitlines()] == [
        dict(kind=k, seconds=10., t=999) for k in ("quest", "map")]


def test_area_and_manual(tmp_path):
    timers = SpeedTimers(tmp_path)
    state = dict(recorded_seconds=1)
    timers.live('Generating level 4 area "G1_town" with seed 7', state)
    assert not timers.active
    timers.live('Generating level 4 area "G1_4" with seed 8', state)
    timers.live("You have entered Forest.", state)
    timers.live("You have entered Cave.", state)
    assert not timers.active
    timers.start("map", state)
    state.update(recorded_seconds=5, session="b", last_frame_t=7)
    timers.live('Generating level 4 area "G1_5" with seed 9', state)
    assert timers.elapsed("map", state) == 4
    (tmp_path / "sessions" / "b").mkdir(parents=True)
    timers.finish("map", state)
    assert timers.results["map"] == 4
