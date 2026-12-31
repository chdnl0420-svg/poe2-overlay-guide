from datetime import datetime
import hashlib

import pytest

from play_runtime.demo_observation import observed_area, frame_context, policy_context


def line(ms, body, pid=912, level="INFO"):
    clock = datetime.fromtimestamp(1_700_000_000 + ms / 1000).strftime("%Y/%m/%d %H:%M:%S")
    return f"{clock} {ms} 9abc [{level} Client {pid}] {body}"


def captured(lines, *, panels=(), start=1., capture=3., segment=4, session="demo", real_t=None):
    jpeg = b"recorded jpeg"
    shot = dict(captureStart=capture if real_t is None else real_t, capturedAt=1_700_000_000 + capture)
    area = observed_area(lines, 912, 1_699_999_999)
    manifest = dict(segment=segment, t=capture)
    context = frame_context(session, manifest, shot, jpeg, panels, False, start, area)
    manifest.update(capture_context=context)
    return manifest, jpeg


def current_map():
    return [line(400, 'Generating level 80 area "MapForest" with seed 111', level="DEBUG"),
            line(600, "[SCENE] Set Source [Forest]"),
            line(900, "[LOADING SCREEN] (Forest) Duration = 0.3 seconds")]


def test_same_recording_instance_and_log_clock_confirm_only_observed_progress():
    row, jpeg = captured(current_map() + [line(2200, ": Map Completed: Forest")])
    c = row["capture_context"]
    assert (c["zone"], c["area"], c["seed"], c["panels"], c["utc_ms"]) == ("Forest", "MapForest", "111", [], 1_700_000_003_000)
    assert c["map_complete_t"] == 2.2
    assert policy_context(row, "demo", hashlib.sha256(jpeg).digest()) == ("field", {"map_cleared": True})
    for k in ("need_waystone_supply", "dead_hideout_portal", "map_overtime"):
        assert c[k] is None


@pytest.mark.parametrize("reason", ["no_owner", "wrong_pid", "prior_segment", "wrong_map", "chat",
                                    "future", "changed_instance", "wrong_clock", "repeated_capture"])
def test_invalid_or_stale_progress_never_becomes_false_or_true(reason):
    source = current_map()
    event = line(2200, ": Map Completed: Forest")
    args = {}
    if reason == "no_owner":
        event = ""
    elif reason == "wrong_pid":
        event = line(2200, ": Map Completed: Forest", pid=8)
    elif reason == "prior_segment":
        args["start"] = 2.4
    elif reason == "wrong_map":
        event = line(2200, ": Map Completed: Quarry")
    elif reason == "chat":
        event = line(2200, "#someone: Map Completed: Forest")
    elif reason == "future":
        event = line(4200, ": Map Completed: Forest")
    elif reason == "changed_instance":
        source += [event, line(2500, 'Generating level 80 area "MapForest" with seed 222', level="DEBUG"),
                   line(2600, "[SCENE] Set Source [Forest]"),
                   line(2700, "[LOADING SCREEN] (Forest) Duration = 0.1 seconds")]
        event = ""
    elif reason == "wrong_clock":
        event = event.replace("2023/", "2025/")
    elif reason == "repeated_capture":
        args["real_t"] = 2.9
    row, jpg = captured(source + [event], **args)
    assert policy_context(row, "demo", hashlib.sha256(jpg).digest())[1] == {}


def test_known_panel_and_unknown_log_are_distinct_and_frame_identity_is_checked():
    row, jpg = captured([], panels=("inventory", "stash"))
    digest = hashlib.sha256(jpg).digest()
    assert policy_context(row, "demo", digest) == ("stash", {})
    assert policy_context(row, "other", digest) == (None, {})
    assert policy_context(row, "demo", bytes(32)) == (None, {})
    assert policy_context(dict(row, t=4.), "demo", digest) == (None, {})
    assert policy_context(dict(row, segment=5), "demo", digest) == (None, {})
    row, jpg = captured([], panels=None)
    assert row["capture_context"]["panels"] is None
    assert policy_context(row, "demo", hashlib.sha256(jpg).digest()) == (None, {})
    assert policy_context({"kind": "town"}, "old", bytes(32)) == ("hideout", {})
