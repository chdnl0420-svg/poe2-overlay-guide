from play_runtime.vision_score_scene import Scene
import time

import numpy as np


def test_v11509_score_run_offer_saves_policy_nonblocking_and_close_flushes(tmp_path, monkeypatch):
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_run import ScoreRun

    run = ScoreRun(tmp_path, None, "v11509-async-save")

    class FakeNet:
        def predict(self, before_frame, after_frame, point, act_vec, zk):
            return 0.15, 0.05, np.zeros(64, dtype=np.float32)

    run.reward_net = FakeNet()
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound = {"move_up": "w", "flask": "1"}

    orig_write = ScorePolicy._write_snapshot
    write_calls = []

    def slow_write(self, payload):
        write_calls.append(payload[2])
        time.sleep(0.25)
        return orig_write(self, payload)

    monkeypatch.setattr(ScorePolicy, "_write_snapshot", slow_write)

    run.policy.updates = 95
    from play_runtime.vision_score_scene import Scene
    observed=Scene("hideout",inventory_closed=True,life=1.,signals=("life_confirmed",))
    p1 = run.offer(frame, captured=10.0, zone="HideoutShrine:1", kind="hideout", atlas=False, scene=observed, bound=bound)
    assert p1 is not None and p1.offered>1
    run.ack(p1, True, 10.1)

    t0 = time.perf_counter()
    p2 = run.offer(frame, captured=12.0, zone="HideoutShrine:1", kind="hideout", atlas=False, scene=observed, bound=bound)
    elapsed = time.perf_counter() - t0
    assert p2 is not None
    assert run.policy.updates == 96
    assert elapsed < 0.15
    assert run.policy.save_async() is False

    run.close()
    assert len(write_calls) == 1
    reloaded = ScorePolicy(tmp_path / "score_rl", run.policy.state_dim, run.policy.action_dim)
    assert reloaded.updates == 96

    def fail_write(self, payload):
        raise OSError("disk full")

    monkeypatch.setattr(ScorePolicy, "_write_snapshot", fail_write)
    assert run.policy.save_async() is True
    try:
        run.policy.wait_save(timeout=2.0)
        assert False
    except OSError as exc:
        assert "disk full" in str(exc)


def test_v11509_town_treats_zone_as_hideout_without_map_overtime(tmp_path):
    from play_runtime.vision_score_run import ScoreRun

    run = ScoreRun(tmp_path, None, "v11509-town")
    run.book.private_hub = "HideoutShrine:1"
    run.book.unfinished = "Map_Old:1"
    run.book.seen.add("Map_Old:1")
    run.book.overtime_zones.add("Map_Old:1")
    run.book.overtime_return = "Map_Old:1"

    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound = {"move_up": "w", "flask": "1"}

    p_hub = run.offer(frame, scene=Scene("hideout", inventory_closed=True), captured=10.0, zone="HideoutShrine:1", kind="hideout", atlas=False, bound=bound)
    assert p_hub.screen == "hideout"
    assert p_hub.state[1426] == 1.0
    run.ack(p_hub, True, 10.1)

    p_town = run.offer(frame, captured=12.0, zone="G_Endgame_Town:1", kind="town", atlas=False, bound=bound, scene=Scene("town", inventory_closed=True))
    assert p_town.screen == "town" and p_town.state[1416] == 1.0
    assert p_town.state[1426] == 1.0
    assert p_town.state[1438] == 0.0
    assert p_town.state[1439] == 0.0
    assert run.book.private_hub == "HideoutShrine:1"
    assert "G_Endgame_Town:1" not in run.book.play_seconds
    assert "G_Endgame_Town:1" not in run.book.overtime_zones


def test_v11509_worker_heartbeat_refresh_helper_respects_interval():
    from play_runtime.vision_session import _refresh_worker_heartbeats_if_due

    writes = []

    class FakeBot:
        STATUS_FILE = "status.json"
        STREAM_STATUS_FILE = "stream.json"

    class FakeCancel:
        def is_set(self):
            return False

    t1 = _refresh_worker_heartbeats_if_due(
        FakeBot(),
        {"pid": 1, "running": True},
        FakeCancel(),
        last_hb_mono=100.0,
        now_mono=100.2,
        writer=lambda bot, sample, cancel, **kw: writes.append(kw.get("now")),
    )
    assert t1 == 100.0 and len(writes) == 0

    t2 = _refresh_worker_heartbeats_if_due(
        FakeBot(),
        {"pid": 1, "running": True},
        FakeCancel(),
        last_hb_mono=100.0,
        now_mono=100.5,
        writer=lambda bot, sample, cancel, **kw: writes.append(kw.get("now")),
    )
    assert t2 == 100.5 and len(writes) == 1
