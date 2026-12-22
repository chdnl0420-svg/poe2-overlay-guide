import numpy as np

from play_runtime.combat_priority import adds_first


def test_stable_groups_and_boss_markers():
    bosses = [dict(kind="hover", **{key: True}) for key in
              ("markLocked", "bossHold", "largeBody", "rollPrediction")]
    bosses.extend([dict(kind="boss_hold"), dict(kind="hp_bar", barPixels=8,
                                              bossTitle=np.ones(3))])
    adds = [dict(kind="hp_bar", barPixels=10, rarity=r)
            for r in ("rare", "normal", "magic")]
    adds.extend([dict(kind="hover"), dict(kind="motion", outlineVerified=True),
                 dict(kind="motion", damageConfirmed=True)])
    others = [dict(kind="motion"), dict(kind="hp_bar", barPixels=0),
              dict(kind="hover", misses=1), dict(kind="hover", dead=True),
              dict(kind="hover", attackAllowed=False)]
    boxes = bosses + others + adds
    ordered, found = adds_first(boxes, ("boss", .5, None))
    assert found is True
    assert list(map(id, ordered)) == list(map(id, adds + others + bosses))
    assert adds_first(others, True) == (others, False)


def test_near_boss_with_individual_health():
    near = dict(kind="hover", aimX=101, aimY=100)
    hp = dict(near, kind="hp_bar", barPixels=6)
    raw = dict(kind="motion")
    assert adds_first([near, raw, hp], True, (100, 100)) == ([hp, raw, near], True)


def test_no_live_boss_preserves_order():
    boxes = [dict(kind="boss_hold"), dict(kind="hover")]
    for bar in (None, False, ("rare", .7, None), ("boss", 0, None)):
        assert adds_first(boxes, bar) == (boxes, False)
