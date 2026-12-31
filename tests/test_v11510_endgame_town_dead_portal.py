from play_runtime.vision_score_scene import Scene
import numpy as np


def test_v11510_endgame_town_preserves_dead_portal_while_act_town_defaults_false(tmp_path, monkeypatch):
    from play_runtime.vision_score_run import ScoreRun

    calls = []
    audits = []

    class FakeNet:
        def predict(self, before_frame, after_frame, point, act_vec, zk):
            calls.append((act_vec.copy(), zk))
            return -0.5, 0.1, np.zeros(64, dtype=np.float32)

    monkeypatch.setattr(
        "play_runtime.vision_score_run.enqueue_audit_sample",
        lambda audit_dir, bf, af, vec, score, unc, meta: audits.append(dict(meta)),
    )

    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    bound = {"move_up": "w", "flask": "1"}

    run = ScoreRun(tmp_path / "endgame", None, "v11510-endgame-town")
    run.reward_net = FakeNet()
    run.book.private_hub = "HideoutShrine:1"
    run.book.unfinished = "Map_HildaCampsite:514515454"
    run.book.seen.add("Map_HildaCampsite:514515454")
    run.book.overtime_zones.add("Map_HildaCampsite:514515454")
    run.book.overtime_return = "Map_HildaCampsite:514515454"

    p1 = run.offer(frame, captured=10.0, zone="G_Endgame_Town:1", kind="town", atlas=False, bound=bound, scene=Scene("town", inventory_closed=True))
    assert p1.screen == "town" and p1.state[1416] == 1.0
    assert p1.state[1426] == 1.0
    assert p1.state[1438] == 0.0 and p1.state[1439] == 0.0
    assert run.book.private_hub == "HideoutShrine:1"
    assert "G_Endgame_Town:1" not in run.book.play_seconds
    assert "G_Endgame_Town:1" not in run.book.overtime_zones
    run.ack(p1, True, 10.1)

    run._audit_counter = 24
    p2 = run.offer(frame, captured=12.0, zone="G_Endgame_Town:1", kind="town", atlas=False, bound=bound, scene=Scene("town", inventory_closed=True))
    assert p2.state[1426] == 1.0
    assert calls[-1][0][53] == 1.0
    run.wait_audits()
    assert audits[-1]["dead_hideout_portal"] is True

    act_run = ScoreRun(tmp_path / "act", None, "v11510-act-town")
    act_run.reward_net = FakeNet()
    p_act = act_run.offer(frame, captured=10.0, zone="Clearfell_Encampment:1", kind="town", atlas=False, bound=bound, scene=Scene("town", inventory_closed=True))
    assert p_act.screen == "town" and p_act.state[1416] == 1.0
    assert p_act.state[1426] == 0.0
