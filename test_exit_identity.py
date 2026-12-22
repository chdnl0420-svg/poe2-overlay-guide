import pytest
import play_runtime.poe2_quest_goal_matcher as matcher


@pytest.fixture
def exit_profile(monkeypatch):
    def normalize(text):
        return "".join((text or "").lower().split())

    entries = [
        {
            "name_ko": "StartZone",
            "aliases_ko": ["Start"],
            "connected_zones": ["GoldenGate", "SilverGate"],
        },
        {
            "name_ko": "GoldenGate",
            "aliases_ko": ["GoldenArch", "GG", "SharedGate"],
            "connected_zones": [],
        },
        {
            "name_ko": "SilverGate",
            "aliases_ko": ["SilverArch", "SG", "SharedGate"],
            "connected_zones": [],
        },
        {
            "name_ko": "HiddenGate",
            "aliases_ko": ["HiddenArch"],
            "connected_zones": [],
        },
    ]

    catalog = {
        normalize(alias): entry
        for entry in entries
        for alias in [entry["name_ko"], *entry["aliases_ko"]]
    }

    monkeypatch.setattr(matcher, "normalize_ko_text", normalize)
    monkeypatch.setattr(matcher, "_load_zone_catalog", lambda: catalog)
    return {"currentZone": "StartZone"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("GoldenGate", "GoldenGate"),
        (" silver GATE ", "SilverGate"),
        ("GoldenArch", "GoldenGate"),
        ("SilverArch", "SilverGate"),
        ("GG", "GoldenGate"),
        ("SG", "SilverGate"),
        ("xxGoldenGateyy", "GoldenGate"),
        ("xxSilverArchyy", "SilverGate"),
        ("GoldenGat", "GoldenGate"),
        ("SilvrGate", "SilverGate"),
        ("GoldenGateSilverGate", ""),
        ("SharedGate", ""),
        ("xxSharedGateyy", ""),
        ("HiddenGate", ""),
        ("HiddenArch", ""),
        ("UnknownPlace", ""),
        ("Gate", ""),
        ("Gol", ""),
        ("xxGGyy", ""),
        ("", ""),
        (None, ""),
    ],
)
def test_canonical_exit(monkeypatch, exit_profile, text, expected):
    assert matcher.canonical_exit(text, exit_profile) == expected


def test_canonical_exit_current_zone_alias(exit_profile):
    assert matcher.canonical_exit("GoldenGate", {"currentZone": "Start"}) == "GoldenGate"


def test_canonical_exit_unknown_zone(exit_profile):
    assert matcher.canonical_exit("GoldenGate", {"currentZone": "Unknown"}) == ""
    assert matcher.canonical_exit("GoldenGate", {}) == ""
    assert matcher.canonical_exit("GoldenGate", None) == ""


def test_canonical_exit_no_connections(exit_profile):
    assert matcher.canonical_exit("SilverGate", {"currentZone": "GoldenGate"}) == ""


def test_canonical_exit_ambiguous_fuzzy_match(monkeypatch, exit_profile):
    catalog = matcher._load_zone_catalog()
    catalog["goldengate"]["aliases_ko"].append("NorthGateA")
    catalog["silvergate"]["aliases_ko"].append("NorthGateB")

    assert matcher.canonical_exit("NorthGateX", exit_profile) == ""
    assert matcher.canonical_exit("NorthGateA", exit_profile) == "GoldenGate"


def test_canonical_exit_insufficient_margin(monkeypatch, exit_profile):
    catalog = matcher._load_zone_catalog()
    catalog["goldengate"]["aliases_ko"].append("NorthGateA")
    catalog["silvergate"]["aliases_ko"].append("NorthGatBB")

    assert matcher.canonical_exit("NorthGateX", exit_profile) == ""


def test_canonical_exit_exact_before_containment(exit_profile):
    catalog = matcher._load_zone_catalog()
    catalog["silvergate"]["aliases_ko"].append("GoldenGateEast")

    assert matcher.canonical_exit("GoldenGateEast", exit_profile) == "SilverGate"


@pytest.mark.parametrize(
    ("old", "fresh", "expected"),
    [
        (None, None, False),
        (None, (10, 10, "GoldenGate"), False),
        ((10, 10, "GoldenGate"), None, False),
        ((10, 10, "GoldenGate"), (14, 10, "GoldenGate"), True),
        ((10, 10, "GoldenGate"), (14, 11, "GoldenGate"), False),
        ((10, 10, "GoldenGate"), (13, 13, "GoldenGate"), False),
        ((10, 10, "GoldenGate"), (12, 12, "GoldenArch"), True),
        ((10, 10, "GoldenGate"), (10, 10, "GoldenGat"), True),
        ((10, 10, "GoldenGate"), (10, 10, "SilverGate"), False),
        ((10, 10, "GoldenGate"), (10, 10, "UnknownPlace"), False),
        ((10, 10, "UnknownPlace"), (10, 10, "unknown place"), True),
        ((10, 10, "UnknownPlace"), (10, 10, "OtherPlace"), False),
        ((10, 10, ""), (10, 10, ""), False),
        ((10, 10, " "), (10, 10, ""), False),
        ((10, 10, None), (10, 10, None), False),
        ((10, 10, "GoldenGate"), (10, 10, ""), False),
    ],
)
def test_same_exit(exit_profile, old, fresh, expected):
    assert matcher.same_exit(old, fresh, exit_profile) is expected


def test_object_mission():
    from play_runtime.poe2_quest_goal_matcher import object_mission

    entry = {
        "default_goal_type": "object",
        "default_goal_target": "Final Letter",
        "connected_zones": ["Spire of Deshar", "", "   ", None, "Path of Mourning"],
    }
    expected = ("Final Letter", ["Spire of Deshar", "Path of Mourning"])

    assert object_mission(entry, "Find the Final Letter", "object") == expected
    assert object_mission(entry, "Deliver the Final Letter", "deliver") is None
    assert object_mission(entry, "Enter the Spire of Deshar", "entrance") == expected
    assert object_mission(entry, "Explore Deshar", "unknown") == expected

    non_object_entry = {
        "default_goal_type": "boss",
        "default_goal_target": "Jamanra",
        "connected_zones": ["Spire of Deshar"],
    }
    assert object_mission(non_object_entry, "Defeat Jamanra", "object") is None

    empty_target_entry = {
        "default_goal_type": "object",
        "default_goal_target": "   ",
        "connected_zones": ["Spire of Deshar"],
    }
    assert object_mission(empty_target_entry, "Find object", "object") is None
