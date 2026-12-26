import numpy as np
import pytest

from play_runtime import vision_aux_evidence as aux


def scene():
    return np.random.default_rng(42).integers(10, 45, (576, 960, 3), dtype=np.uint8)


@pytest.mark.parametrize("action,zone", [("open_portal", "field"), ("click_activate", "hideout")])
def test_portal(action, zone):
    verifier = aux.AuxEvidence()
    frame = scene()
    verifier.acknowledge(action, frame, now_mono=1)
    frame[190:240, 300:330] = (230, 130, 0)
    for t in (1.2, 1.4):
        assert verifier.observe(frame, now_mono=t, zone_kind=zone) == {}
    frame[170:179, 290:350] = 240
    assert verifier.observe(frame, now_mono=1.5, zone_kind=zone) == {}
    frame[190:240, 330:333] = (230, 130, 0)
    assert verifier.observe(frame, now_mono=1.6, zone_kind=zone) == {"new_portal_confirmed": True}
    assert verifier.observe(frame, now_mono=2, zone_kind=zone) == {}


@pytest.mark.parametrize("failure", ["blink", "zone", "late", "existing", "panel", "shift", "pickup", "invalid"])
def test_rejected(failure, monkeypatch):
    verifier = aux.AuxEvidence()
    frame = scene()
    if failure == "existing":
        frame[190:240, 300:330] = (230, 130, 0)
    verifier.acknowledge("pickup" if failure == "pickup" else "open_portal", frame, now_mono=1)
    monkeypatch.setattr(aux, "detect_stash_inventory_open_bgr", lambda f: failure == "panel")
    if failure == "shift":
        frame[:] = 100
    for i in range(3):
        frame[190:240, 300:330+i] = 0 if failure == "blink" and i == 1 else (230, 130, 0)
        assert verifier.observe(None if failure == "invalid" else frame,
                                now_mono=(6 if failure == "late" else 2) + i * .2,
                                zone_kind="town" if failure == "zone" else "field") == {}


@pytest.mark.parametrize("case", ["ok", "missing", "mixed", "reserved", "equipped", "closed", "guild", "occupied"])
def test_transfer(monkeypatch, case):
    frame = scene()
    frame[92:437, 38:326] = 15
    frame[273:434, 600:907] = 15
    icon = scene()[:18, :16] * 5
    frame[280:298, 605:621] = icon
    slot = aux.detect_depositable_inventory_slots_bgr(frame)[0]
    if case in ("reserved", "equipped"):
        slot = (.91, .5) if case == "reserved" else (.65, .3)
    monkeypatch.setattr(aux, "_personal_title", lambda f: case != "guild")
    monkeypatch.setattr(aux, "detect_stash_inventory_open_bgr", lambda f: True)
    verifier = aux.AuxEvidence()
    verifier.acknowledge("ctrl_click_stash", frame, now_mono=0, slot=slot)
    if case == "closed":
        monkeypatch.setattr(aux, "detect_stash_inventory_open_bgr", lambda f: False)
    if case != "occupied":
        frame[280:298, 605:621] = 15
    if case != "missing":
        frame[97:115, 42:58] = icon
    if case == "mixed":
        frame[97:115, 66:82] = icon
    expected = {"deposited_slot": slot} if case == "ok" else {}
    assert verifier.observe(frame, now_mono=.5, zone_kind="hideout") == expected
    assert verifier.observe(frame, now_mono=.8, zone_kind="hideout") == {}
