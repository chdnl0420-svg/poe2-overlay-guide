from play_runtime import poe2_local_reflex_bot as bot


TRAVEL = dict(farmingFallback=True, originZone="A", fallbackZone="B", farmDestination="B")


def test_timeout_survives_death_and_zone_dropout():
    grace = bot.DepartureGrace()
    grace.observe(TRAVEL, 10)
    assert grace.suppress("A", False, 14.999)
    assert not grace.suppress("A", False, 15)
    grace.observe(dict(TRAVEL, deaths=2), 16)
    assert not grace.suppress("", False, 16)
    assert not grace.suppress("A", False, 17)
    assert bot.death_departure(TRAVEL, "A")  # Controller still owns travel.


def test_boss_consumes_grace_even_if_bar_flickers():
    grace = bot.DepartureGrace()
    grace.observe(TRAVEL, 1)
    assert not grace.suppress("A", True, 1)
    grace.observe(TRAVEL, 2)
    assert not grace.suppress("A", False, 2)


def test_new_source_target_or_restarted_intent_gets_new_grace():
    grace = bot.DepartureGrace()
    grace.observe(TRAVEL, 0)
    grace.observe(dict(TRAVEL, originZone="C"), 6)
    assert grace.suppress("C", False, 6)
    changed = dict(TRAVEL, originZone="C", fallbackZone="D", farmDestination="D")
    grace.observe(changed, 12)
    assert grace.suppress("C", False, 12)
    grace.observe(dict(changed, farmReturning=True), 18)
    assert not grace.suppress("C", False, 18)
    grace.observe(changed, 19)
    assert grace.suppress("C", False, 19)
