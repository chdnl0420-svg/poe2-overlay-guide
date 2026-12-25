from datetime import datetime

import pytest

from play_runtime import vision_session as session
from test_vision_practice_ppo_wire import Controller
from test_vision_sustained_session import _make_sustained_env


@pytest.mark.parametrize("gap", [False, True])
@pytest.mark.parametrize("walking", [False, True])
def test_field_quest_tail(tmp_path, monkeypatch, gap, walking):
    log = tmp_path / "Client.txt"
    build = session._build_zone_tracker
    monkeypatch.setattr(session, "_build_zone_tracker", lambda **kw: build(log_path=log, **kw))

    def write(name, pid=123, phases=("Started", "Completed")):
        with log.open("a", encoding="utf-8") as stream:
            for phase in phases:
                stream.write(f"{datetime.now():%Y/%m/%d %H:%M:%S} [INFO Client {pid}] Quest {phase}: {name}\n")

    write("old")
    joint = ["move_up", "mouse_right"]
    proposals = [["move_up"], ["move_up"], joint, joint, joint] if walking else [joint] * 4
    completion = len(proposals) - 2
    env = _make_sustained_env(
        tmp_path, monkeypatch, controller_zone="Deshar",
        predictions=[dict(keys=keys, cursor=[.5, .4], confidence=.95) for keys in proposals],
    )
    controller = Controller(["move_up"])
    monkeypatch.setattr(session, "PracticePPO", lambda root, predictor: controller)
    observe = controller.observe
    quests = []

    def record(frame, t, **kwargs):
        observe(frame, t, **kwargs)
        quests.append(kwargs.get("quest"))
        if len(quests) == 1:
            write("foreign", 456)
            with log.open("a", encoding="utf-8") as stream:
                stream.write("Quest Completed: Deshar\n")
            write("fresh", phases=("Started",))
        elif len(quests) == completion:
            write("fresh", phases=("Completed",))
            if gap:
                env.clock[0] += 1
        elif len(quests) == completion + 1 and not gap:
            write("fresh")

    monkeypatch.setattr(controller, "observe", record)
    session.run(env.root, env.cancel, env.statuses.append, practice=True, preview=False)
    if walking:
        expected = ["observe", "invalidate"] * 2 + ["observe"]
        expected += ["invalidate"] if gap else ["choose", "pre", "ack"]
        assert [e[0] for e in controller.events[:len(expected)]] == expected
    assert [bool(q) for q in quests] == [False] * completion + [not gap, False]
    if not gap:
        assert quests[completion]["verified"] is True and quests[completion]["completed"] is True
