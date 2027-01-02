import json
import numpy as np
import pytest

from play_runtime.vision_expedition import Expedition
from play_runtime.vision_score_run import ScoreRun


def test_v11504_telemetry_tracks_clear_return_cycle_and_overtime_without_rule_rewards(tmp_path, monkeypatch):
    exp = Expedition(tmp_path / "score_rl")
    exp.private_hub = "HideoutShrine:1"
    exp.seen.update(("MapA:1", "MapB:1"))
    exp.cleared.update(("MapA:1", "MapB:1"))
    exp.returned.update(("MapA:1", "MapB:1"))
    exp.play_seconds = {"MapA:1": 300.0, "MapB:1": 300.0}
    exp.save()

    run = ScoreRun(tmp_path, None, "v11504-telemetry")
    assert run.book.mean_duration() == pytest.approx(300.0)

    class FixedNet:
        def predict(self, before, after, cursor, action_vec, zone_kind):
            return 0.42, 0.1, np.zeros(64, dtype=np.float32)

    run.reward_net = FixedNet()
    frame = np.full((576, 960, 3), 30, dtype=np.uint8)
    complete_state = {"on": False}
    monkeypatch.setattr(run, "_poll_map_complete_banner", lambda _f, _t: complete_state["on"])

    def step(t, zone, kind, atlas):
        off = run.offer(frame, captured=t, zone=zone, kind=kind, atlas=atlas, deaths=0, bound=("move_up",))
        if off is not None:
            run.ack(off, True, t + 0.02)
        return off

    step(1.0, "HideoutShrine:1", "hideout", False)
    step(2.0, "MapClear:1", "combat", True)
    assert "MapClear:1" in run.book.seen
    assert "MapClear:1" in run.book.play_seconds

    step(3.5, "MapClear:1", "combat", True)
    assert run.book.play_seconds["MapClear:1"] == pytest.approx(1.5)
    assert set(run.last_rewards.keys()) == {"reward_net"}

    complete_state["on"] = True
    step(4.5, "MapClear:1", "combat", True)
    step(5.5, "MapClear:1", "combat", True)
    assert "MapClear:1" in run.book.cleared
    assert run.book.last_clear == "MapClear:1"
    assert set(run.last_rewards.keys()) == {"reward_net"}

    complete_state["on"] = False
    step(7.0, "HideoutShrine:1", "hideout", False)
    assert "MapClear:1" in run.book.returned

    step(8.5, "MapNext:2", "combat", True)
    assert run.book.cycles == 1
    assert run.book.active_tier is None
    assert "MapNext:2" in run.book.seen
    assert set(run.last_rewards.keys()) == {"reward_net"}

    run.book.play_seconds["MapNext:2"] = 605.0
    step(10.0, "MapNext:2", "combat", True)
    assert run.book.is_overtime("MapNext:2") is True
    assert "MapNext:2" in run.book.overtime_zones
    assert set(run.last_rewards.keys()) == {"reward_net"}
    run.close()


def test_v11504_banner_poll_guards_empty_frame_throttle_and_boss_reset(tmp_path):
    run = ScoreRun(tmp_path, None, "v11504-banner-guards")
    assert run._poll_map_complete_banner(np.zeros((0, 960, 3), dtype=np.uint8), 1.0) is False
    assert run._poll_map_complete_banner(np.zeros((100, 100, 3), dtype=np.uint8), 2.0) is False
    assert run._poll_map_complete_banner(np.zeros((576, 960, 3), dtype=np.uint8), 2.2) is None

    run._last_boss_seen = 10.0
    f = np.zeros((576, 960, 3), dtype=np.uint8)
    run._observe_zone_telemetry(f, "MapA:1", "combat", True, 0, 11.0)
    run._observe_zone_telemetry(f, "MapA:1", "combat", True, 0, 12.5)
    assert run.book.play_seconds["MapA:1"] == pytest.approx(1.5)
    run._observe_zone_telemetry(f, "MapB:2", "combat", True, 0, 13.0)
    assert run._last_boss_seen == -100.0
    run.close()


def test_v11504_audit_sample_includes_map_overtime_and_cleared_metadata_and_triggers_in_map(tmp_path, monkeypatch):
    exp = Expedition(tmp_path / "score_rl")
    exp.private_hub = "HideoutShrine:1"
    exp.seen.update(("MapA:1", "MapB:1", "MapLong:9"))
    exp.cleared.update(("MapA:1", "MapB:1"))
    exp.play_seconds = {"MapA:1": 200.0, "MapB:1": 200.0, "MapLong:9": 520.0}
    exp.unfinished = exp.zone = "MapLong:9"
    exp.kind = "combat"
    exp.save()

    run = ScoreRun(tmp_path, None, "v11504-audit-meta")

    class LowUncNet:
        def predict(self, before, after, cursor, action_vec, zone_kind):
            return 0.1, 0.05, np.zeros(64, dtype=np.float32)

    run.reward_net = LowUncNet()
    monkeypatch.setattr(run, "_poll_map_complete_banner", lambda _f, _t: False)

    captured_meta = []
    import play_runtime.vision_score_run as vsr
    orig_enqueue = vsr.enqueue_audit_sample

    def spy_enqueue(audit_dir, before, after, vec, score, unc, meta):
        captured_meta.append(dict(meta))
        return orig_enqueue(audit_dir, before, after, vec, score, unc, meta)

    monkeypatch.setattr(vsr, "enqueue_audit_sample", spy_enqueue)

    f1 = np.full((576, 960, 3), 25, dtype=np.uint8)
    f2 = np.full((576, 960, 3), 70, dtype=np.uint8)
    from play_runtime.vision_score_scene import Scene
    monkeypatch.setattr(run.policy,"choose",lambda *args,**kwargs:1)

    for i in range(6):
        t = 10.0 + i * 1.6
        img = f1 if i % 2 == 0 else f2
        view=Scene("field",life=.9,frame=img,inventory_closed=True,signals=("life_confirmed",))
        off = run.offer(img, captured=t, zone="MapLong:9", kind="combat", atlas=True, deaths=0, bound=("move_up",), scene=view)
        if off is not None:
            assert off.offered>1 and off.action.keys==("move_up",)
            run.ack(off, True, t + 0.02)

    run.wait_audits()
    assert len(captured_meta) >= 1
    last_meta = captured_meta[-1]
    assert last_meta["map_overtime"] is True
    assert last_meta["map_cleared"] is False
    assert last_meta["map_play_seconds"] >= 520.0
    assert last_meta["map_mean_seconds"] == pytest.approx(200.0)
    run.close()
