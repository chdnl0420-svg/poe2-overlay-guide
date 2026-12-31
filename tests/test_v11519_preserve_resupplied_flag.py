from pathlib import Path
import shutil

import numpy as np


def _setup_run(tmp_path, monkeypatch):
    from play_runtime.vision_score_run import ScoreRun

    src = Path(__file__).resolve().parent.parent / "data" / "score_policy_v1.npz"
    assert src.is_file()
    rl_dir = tmp_path / "score_rl"
    rl_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, rl_dir / "score_policy_v1.npz")
    monkeypatch.setattr("play_runtime.vision_score_run.enqueue_audit_sample", lambda *a, **k: None)
    return ScoreRun


def test_v11519_supplied_reload_in_hideout_suppresses_45s_false_trigger(tmp_path, monkeypatch):
    from play_runtime.vision_expedition import Expedition

    ScoreRun = _setup_run(tmp_path, monkeypatch)
    exp = Expedition(tmp_path / "score_rl")
    exp.zone = "HideoutShrine:1"
    exp.kind = "hideout"
    exp.private_hub = "HideoutShrine:1"
    exp.supplied = True
    exp.need_supply = False
    exp.save()

    run = ScoreRun(tmp_path, None, "v11519-reload-supplied")
    assert run._hideout_resupplied is True
    assert run.need_waystone_supply() is False

    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound = {"move_up": "w", "flask": "1"}

    p1 = run.offer(frame, captured=100.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p1.state[1437] == 0.0
    assert run.need_waystone_supply() is False
    run.ack(p1, True, 100.1)

    p2 = run.offer(frame, captured=160.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p2.state[1437] == 0.0
    assert run.need_waystone_supply() is False
    assert run.book.need_supply is False
    run.ack(p2, True, 160.1)

    run.observe_log_scene("[SCENE] Set Source [아틀라스]")
    run.observe_log_scene("[SCENE] Set Source [성소 은신처]")
    assert run.need_waystone_supply() is True
    assert run._hideout_resupplied is False
    p3 = run.offer(frame, captured=165.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p3.state[1437] == 1.0


def test_v11519_combat_entry_resets_resupplied_and_return_rearms_45s_timer(tmp_path, monkeypatch):
    from play_runtime.vision_expedition import Expedition

    ScoreRun = _setup_run(tmp_path, monkeypatch)
    exp = Expedition(tmp_path / "score_rl")
    exp.zone = "HideoutShrine:1"
    exp.kind = "hideout"
    exp.private_hub = "HideoutShrine:1"
    exp.supplied = True
    exp.need_supply = False
    exp.save()

    run = ScoreRun(tmp_path, None, "v11519-combat-reset")
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound = {"move_up": "w", "flask": "1"}

    p_map = run.offer(frame, captured=10.0, zone="MapSteppe:1", kind="combat", atlas=True, bound=bound)
    assert p_map.state[1437] == 0.0
    assert run._hideout_resupplied is False
    run.ack(p_map, True, 10.1)

    p_ret = run.offer(frame, captured=20.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert run._hideout_resupplied is False
    assert p_ret.state[1437] == 0.0
    run.ack(p_ret, True, 20.1)

    p_45 = run.offer(frame, captured=66.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert run.need_waystone_supply() is True
    assert p_45.state[1437] == 1.0
