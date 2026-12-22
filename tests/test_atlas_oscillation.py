from play_runtime.tab_atlas import blocked_run


POSITIONS = [(995,1022),(998,1019),(995,1022),(991,1023),
             (995,1022),(991,1023),(994,1020),(991,1023)]
CLICKS = [(490,266),(388,431),(454,298),(530,290),
          (453,308),(527,244),(454,309),(458,306)]


def replay(distances, positions=POSITIONS, split=None):
    samples = []
    hits = []
    for i, (pos, (x,y), distance) in enumerate(zip(positions, CLICKS, distances)):
        now = i * .84 + (2 if split == "gap" and i >= 4 else 0)
        goal = "b" if split == "goal" and i >= 4 else "a"
        if split == "combat" and i == 4:
            samples.clear()
        if blocked_run(samples, now, goal, pos, (x-480,y-270), distance):
            hits.append(i)
            assert not samples
    return hits


def test_corridor_reversals():
    assert replay([60,68,60,60,0,0,0,60])
    # Interrupt the old four-known-distance window before it can fire.
    assert replay([60,68,None,60,0,0,0,60])


def test_loop_requires_continuity_and_no_progress():
    for split in ("goal", "gap", "combat"):
        assert not replay([0]*8, split=split)
    assert not replay([60,0,60,0,48,0,48,0])
    assert not replay([0]*8, [(x,0) for x in (0,3,6,9,7,5,3,1)])
    assert not replay([0]*8, [(i*4, i%2*5) for i in range(8)])
