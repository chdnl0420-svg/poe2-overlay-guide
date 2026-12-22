from play_runtime.poe2_local_reflex_bot import BossReviveGate


def test_delayed_boss_hud_and_rearm():
    gate = BossReviveGate()
    assert gate.died("arena", True)
    for t in range(10):
        assert gate.frame("arena", t / 4, False, True)
    assert gate.frame("arena", 2.4, True, True)
    for i in range(12):
        assert gate.frame("arena", 3 + i / 4, False, True)
    assert not gate.frame("arena", 6, False, True)
    assert gate.frame("arena", 7, True, True)
    assert gate.frame("arena", 8, False, True)
    assert not gate.frame("town", 9, False, True)
    assert not gate.frame("arena", 10, True, True)


def test_loading_and_unsafe_frames_break_streak():
    gate = BossReviveGate()
    assert not gate.died("field", False)
    assert not gate.frame("field", 0, False, True)
    assert gate.died("arena", True)
    for i in range(6):
        assert gate.frame("arena", i / 2, False, True)
    gate.interrupt()
    assert gate.frame("arena", 3, False, True)
    assert gate.frame("", 4, False, True)
    assert gate.frame("arena", 5, False, False)
    assert gate.frame("arena", 20, False, True)
    assert gate.frame("arena", 25, False, True)
