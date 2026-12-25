import json
from unittest.mock import Mock

from play_runtime import vision_session as session
from test_vision_sustained_session import _make_sustained_env


def test_attack_timeline(tmp_path):
    diag = session._SessionDiag(tmp_path, preview=False, practice=True)
    try:
        worker = object()
        def report(down, keep, up):
            diag.record_attack_response(worker, "status", {}, dict(
                ok=True, visionAttackStats=dict(down=down, keep=keep, up=up)))

        diag._elapsed_ms_locked = Mock(side_effect=range(100))
        report(1, 0, 0)
        report(1, 0, 0)
        for bad in (True, -1, "1", 1.5, None, 2**100):
            report(2, bad, 1)
        report(1, 1, 0)
        report(1, 1, 1)
        report(0, 0, 0)
        report(1, 1, 1)
        worker = object()
        report(1, 0, 0)
        for button, ok in (("left", True), ("right", False), ("right", True)):
            diag.record_attack_response(worker, "click", dict(button=button), dict(ok=ok))
        diag.record_attack_response(worker, "click", dict(button="right"), dict(ok=True, skipped="cooldown"))
        events = diag._build_snapshots()[2]["inputs"]["attack_events"]
        recent = events.pop("recent")
        assert events == dict(down=2, keep=1, up=1, pulse=1)
        assert [e["kind"] for e in recent] == ["down", "keep", "up", "down", "pulse"]
        assert all(set(e) == {"kind", "at_ms"} and e["at_ms"] >= 0 for e in recent)
        assert recent[0]["at_ms"] < recent[-1]["at_ms"]
        report(1, 100000, 1)
        assert len(diag._build_snapshots()[2]["inputs"]["attack_events"]["recent"]) <= 12
    finally:
        diag.close()


def test_shutdown_release_persisted(tmp_path, monkeypatch):
    def response(action, params, seq):
        if action == "vision_hold":
            return dict(params, ok=True, visionAttackStats=dict(down=1, keep=0, up=0))
        if action == "vision_release":
            return dict(params, ok=True, visionAttackStats=dict(down=1, keep=0, up=1))

    env = _make_sustained_env(
        tmp_path, monkeypatch, worker_action_fn=response,
        predictions=[dict(keys=["mouse_right"], cursor=[0.5, 0.4], confidence=0.95)],
        identify_fn=lambda *args: "Ice_Shot",
    )
    session.run(env.root, env.cancel, env.statuses.append, preview=False, practice=True)
    status = json.loads((env.root / "vision_session_status.json").read_text(encoding="utf-8"))
    events = status["inputs"]["attack_events"]
    assert events["down"] == events["up"] == 1
    assert [e["kind"] for e in events["recent"]] == ["down", "up"]
