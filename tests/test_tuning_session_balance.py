import hashlib
import json
import os

import pytest

from play_runtime import vision_policy as vp


def _write_fast_session(root, name, counts, *, mtime=100, unique_frames=False):
    folder = root / "sessions" / name
    frames_dir = folder / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames = counts["frames"]
    active = counts["active"]
    attack = counts["attack"]
    dodge = counts["dodge"]
    mouse = counts["mouse"]
    assert 0 <= active <= frames
    assert 0 <= attack <= active
    assert 0 <= dodge <= active
    assert attack <= mouse <= active
    base_rel = "frames/f_0000.jpg"
    if not unique_frames:
        (folder / base_rel).write_bytes(f"img:{name}".encode("utf8"))
    lines = []
    for i in range(frames):
        if unique_frames:
            rel = f"frames/f_{i:04d}.jpg"
            (folder / rel).write_bytes(f"img:{name}:{i}".encode("utf8"))
        else:
            rel = base_rel
        actions = []
        cursor = None
        if i < active:
            if i < attack:
                actions.append("mouse_right")
                cursor = [0.25, 0.25]
            elif i < mouse:
                actions.append("mouse_left")
                cursor = [0.75, 0.75]
            if active - dodge <= i < active:
                actions.append("dodge")
            if not actions:
                actions.append("move_up")
        item = dict(t=float(i) * 0.1, frame=rel, actions=actions, segment=1)
        if cursor is not None:
            item["cursor"] = cursor
        lines.append(json.dumps(item))
    manifest = folder / "manifest.jsonl"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf8")
    os.utime(manifest, (mtime, mtime))
    return folder


def _sum_stats(folders, excluded=()):
    keys = ("frames", "active", "attack", "dodge", "mouse")
    totals = {k: 0 for k in keys}
    for folder in folders:
        s = vp._session_stats(folder, excluded)
        if s:
            for k in keys:
                totals[k] += s[k]
    return totals


def test_skewed_quarantine_like_batch_keeps_majority_frames_and_rare_dodges_in_fit(tmp_path):
    root = tmp_path / "training"
    specs = [
        ("s01", dict(frames=340, active=312, attack=0, dodge=0, mouse=4)),
        ("s02", dict(frames=319, active=16, attack=0, dodge=0, mouse=13)),
        ("s03", dict(frames=587, active=585, attack=131, dodge=0, mouse=131)),
        ("s04", dict(frames=120, active=114, attack=94, dodge=0, mouse=94)),
        ("s05", dict(frames=41, active=25, attack=4, dodge=0, mouse=5)),
        ("s06", dict(frames=137, active=36, attack=19, dodge=0, mouse=24)),
        ("s07", dict(frames=28, active=0, attack=0, dodge=0, mouse=0)),
        ("s08", dict(frames=43, active=6, attack=0, dodge=0, mouse=2)),
        ("s09", dict(frames=17, active=0, attack=0, dodge=0, mouse=0)),
        ("s10_giant", dict(frames=3345, active=3178, attack=1084, dodge=1, mouse=1092)),
        ("s11", dict(frames=173, active=162, attack=62, dodge=0, mouse=62)),
        ("s12_big", dict(frames=1406, active=1256, attack=235, dodge=4, mouse=252)),
        ("s13", dict(frames=256, active=210, attack=0, dodge=0, mouse=0)),
        ("s14", dict(frames=25, active=15, attack=0, dodge=0, mouse=0)),
        ("s15_med", dict(frames=811, active=769, attack=177, dodge=1, mouse=179)),
        ("s16_big", dict(frames=1052, active=1012, attack=342, dodge=3, mouse=347)),
        ("s17", dict(frames=6, active=2, attack=0, dodge=0, mouse=2)),
        ("s18", dict(frames=92, active=66, attack=0, dodge=0, mouse=3)),
        ("s19", dict(frames=98, active=79, attack=0, dodge=0, mouse=0)),
        ("s20_small_dodge", dict(frames=119, active=91, attack=40, dodge=1, mouse=41)),
        ("s21", dict(frames=275, active=232, attack=35, dodge=0, mouse=39)),
        ("s22", dict(frames=53, active=3, attack=0, dodge=0, mouse=3)),
        ("s23", dict(frames=46, active=15, attack=0, dodge=0, mouse=1)),
        ("s24", dict(frames=15, active=2, attack=0, dodge=0, mouse=1)),
        ("s25", dict(frames=50, active=26, attack=0, dodge=0, mouse=1)),
    ]
    training = [
        _write_fast_session(root, name, counts, mtime=100 + idx)
        for idx, (name, counts) in enumerate(specs)
    ]

    fit1, tune1 = vp._select_tuning_sessions(training, None, set())
    fit2, tune2 = vp._select_tuning_sessions(training, None, set())
    assert fit1 == fit2 and tune1 == tune2
    assert set(fit1).isdisjoint(tune1)
    assert set(fit1) | set(tune1) == set(training)
    assert tune1

    total = _sum_stats(training)
    fit_s = _sum_stats(fit1)
    tune_s = _sum_stats(tune1)
    assert total["frames"] == 9454
    assert total["dodge"] == 10
    assert tune_s["frames"] * 3 <= total["frames"]
    assert 0.14 <= tune_s["frames"] / total["frames"] <= 0.26
    assert fit_s["frames"] * 3 >= total["frames"] * 2
    assert fit_s["active"] * 2 >= total["active"]
    assert fit_s["attack"] * 2 >= total["attack"]
    assert fit_s["dodge"] * 2 >= total["dodge"]
    assert fit_s["mouse"] * 2 >= total["mouse"]
    assert tune_s["dodge"] >= 1
    assert tune_s["attack"] >= 1
    assert tune_s["mouse"] >= 1
    assert all(p.name != "s10_giant" for p in tune1)


@pytest.mark.parametrize("rare_key", ["dodge", "attack", "mouse", "active"])
def test_single_source_rare_actions_always_stay_in_fit(tmp_path, rare_key):
    root = tmp_path / "training"
    if rare_key == "active":
        specs = [
            ("sole_active", dict(frames=100, active=80, attack=20, dodge=3, mouse=20)),
            ("idle_a", dict(frames=200, active=0, attack=0, dodge=0, mouse=0)),
            ("idle_b", dict(frames=200, active=0, attack=0, dodge=0, mouse=0)),
            ("idle_c", dict(frames=200, active=0, attack=0, dodge=0, mouse=0)),
        ]
    elif rare_key == "dodge":
        specs = [
            ("sole_dodge", dict(frames=100, active=80, attack=20, dodge=5, mouse=20)),
            ("other_a", dict(frames=200, active=150, attack=40, dodge=0, mouse=40)),
            ("other_b", dict(frames=200, active=150, attack=40, dodge=0, mouse=40)),
            ("other_c", dict(frames=200, active=150, attack=40, dodge=0, mouse=40)),
        ]
    elif rare_key == "attack":
        specs = [
            ("sole_attack", dict(frames=100, active=80, attack=20, dodge=2, mouse=20)),
            ("other_a", dict(frames=200, active=150, attack=0, dodge=2, mouse=30)),
            ("other_b", dict(frames=200, active=150, attack=0, dodge=2, mouse=30)),
            ("other_c", dict(frames=200, active=150, attack=0, dodge=2, mouse=30)),
        ]
    else:
        specs = [
            ("sole_mouse", dict(frames=100, active=80, attack=0, dodge=2, mouse=20)),
            ("other_a", dict(frames=200, active=150, attack=0, dodge=2, mouse=0)),
            ("other_b", dict(frames=200, active=150, attack=0, dodge=2, mouse=0)),
            ("other_c", dict(frames=200, active=150, attack=0, dodge=2, mouse=0)),
        ]

    training = [
        _write_fast_session(root, name, counts, mtime=100 + idx)
        for idx, (name, counts) in enumerate(specs)
    ]
    prior = dict(train_sessions=[name for name, _ in specs[1:]], validation_sessions=["v"])
    fit, tune = vp._select_tuning_sessions(training, prior, set())
    assert set(fit).isdisjoint(tune)
    assert set(fit) | set(tune) == set(training)
    if rare_key == "active":
        assert tune == []
        assert fit == training
    else:
        assert training[0] in fit
        assert training[0] not in tune
        assert _sum_stats(fit)[rare_key] == specs[0][1][rare_key]


def test_avoids_bias_toward_long_sessions_and_targets_near_twenty_percent(tmp_path):
    root = tmp_path / "training"
    training = [
        _write_fast_session(
            root,
            "s_long",
            dict(frames=900, active=800, attack=180, dodge=6, mouse=180),
            mtime=100,
        )
    ]
    for i in range(10):
        training.append(
            _write_fast_session(
                root,
                f"s_short_{i:02d}",
                dict(frames=210, active=190, attack=42, dodge=1, mouse=42),
                mtime=101 + i,
            )
        )

    fit, tune = vp._select_tuning_sessions(training, None, set())
    assert set(fit).isdisjoint(tune)
    assert set(fit) | set(tune) == set(training)
    assert training[0] in fit
    assert training[0] not in tune
    total = _sum_stats(training)
    tune_s = _sum_stats(tune)
    assert tune_s["frames"] * 3 <= total["frames"]
    assert abs(tune_s["frames"] / total["frames"] - 0.20) <= 0.05


def test_respects_excluded_hashes_for_balance_and_single_source_protection(tmp_path):
    root = tmp_path / "training"
    s_keep_dodge = _write_fast_session(
        root,
        "s_keep_dodge",
        dict(frames=30, active=30, attack=10, dodge=3, mouse=10),
        mtime=100,
        unique_frames=True,
    )
    s_excluded_dodge = _write_fast_session(
        root,
        "s_excluded_dodge",
        dict(frames=30, active=30, attack=10, dodge=3, mouse=10),
        mtime=101,
        unique_frames=True,
    )
    s_other_a = _write_fast_session(
        root,
        "s_other_a",
        dict(frames=30, active=30, attack=10, dodge=0, mouse=10),
        mtime=102,
        unique_frames=True,
    )
    s_other_b = _write_fast_session(
        root,
        "s_other_b",
        dict(frames=30, active=30, attack=10, dodge=0, mouse=10),
        mtime=103,
        unique_frames=True,
    )
    excluded = {
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (s_excluded_dodge / "frames").glob("*.jpg")
    }
    training = [s_keep_dodge, s_excluded_dodge, s_other_a, s_other_b]

    fit, tune = vp._select_tuning_sessions(training, None, excluded)
    assert set(fit).isdisjoint(tune)
    assert set(fit) | set(tune) == set(training)
    assert s_keep_dodge in fit
    assert s_excluded_dodge not in tune
    assert len(tune) == 1
    assert tune[0] in (s_other_a, s_other_b)
    assert _sum_stats(fit, excluded)["dodge"] == 3


def test_two_comparable_sessions_allowed_but_dominant_session_never_tuned(tmp_path):
    root = tmp_path / "training"
    s_eq_a = _write_fast_session(
        root, "s_eq_a", dict(frames=100, active=80, attack=20, dodge=2, mouse=20), mtime=100
    )
    s_eq_b = _write_fast_session(
        root, "s_eq_b", dict(frames=100, active=80, attack=20, dodge=2, mouse=20), mtime=101
    )
    fit_eq, tune_eq = vp._select_tuning_sessions([s_eq_a, s_eq_b], None, set())
    assert len(fit_eq) == 1 and len(tune_eq) == 1

    s_dom = _write_fast_session(
        root, "s_dom", dict(frames=900, active=800, attack=200, dodge=5, mouse=200), mtime=102
    )
    s_small = _write_fast_session(
        root, "s_small", dict(frames=100, active=80, attack=20, dodge=1, mouse=20), mtime=103
    )
    fit_imb, tune_imb = vp._select_tuning_sessions([s_dom, s_small], None, set())
    assert fit_imb == [s_dom]
    assert tune_imb == [s_small]

    s_dom_nododge = _write_fast_session(
        root, "s_dom_nododge", dict(frames=900, active=800, attack=200, dodge=0, mouse=200), mtime=104
    )
    s_small_dodge = _write_fast_session(
        root, "s_small_dodge", dict(frames=100, active=80, attack=20, dodge=2, mouse=20), mtime=105
    )
    fit_none, tune_none = vp._select_tuning_sessions([s_dom_nododge, s_small_dodge], None, set())
    assert fit_none == [s_dom_nododge, s_small_dodge]
    assert tune_none == []


def test_returns_no_tuning_when_no_safe_independent_sample_exists(tmp_path):
    root = tmp_path / "training"
    s_dodge = _write_fast_session(
        root, "s_dodge", dict(frames=100, active=80, attack=0, dodge=3, mouse=0), mtime=100
    )
    s_attack = _write_fast_session(
        root, "s_attack", dict(frames=100, active=80, attack=20, dodge=0, mouse=20), mtime=101
    )
    s_idle = _write_fast_session(
        root, "s_idle", dict(frames=100, active=0, attack=0, dodge=0, mouse=0), mtime=102
    )
    fit1, tune1 = vp._select_tuning_sessions([s_dodge, s_attack, s_idle], None, set())
    assert fit1 == [s_dodge, s_attack, s_idle]
    assert tune1 == []

    s_idle_2 = _write_fast_session(
        root, "s_idle_2", dict(frames=100, active=0, attack=0, dodge=0, mouse=0), mtime=103
    )
    fit2, tune2 = vp._select_tuning_sessions([s_idle, s_idle_2], None, set())
    assert fit2 == [s_idle, s_idle_2]
    assert tune2 == []

    s_big_a = _write_fast_session(
        root, "s_big_a", dict(frames=400, active=300, attack=50, dodge=2, mouse=50), mtime=104
    )
    s_big_b = _write_fast_session(
        root, "s_big_b", dict(frames=400, active=300, attack=50, dodge=2, mouse=50), mtime=105
    )
    s_tiny_idle = _write_fast_session(
        root, "s_tiny_idle", dict(frames=10, active=0, attack=0, dodge=0, mouse=0), mtime=106
    )
    fit3, tune3 = vp._select_tuning_sessions([s_big_a, s_big_b, s_tiny_idle], None, set())
    assert fit3 == [s_big_a, s_big_b, s_tiny_idle]
    assert tune3 == []
