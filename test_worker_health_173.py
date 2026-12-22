from play_runtime.controller import WorkerHealth


def test_worker_repeated_transient_delays():
    health = WorkerHealth()

    assert health.observe(True, 0.0) == "ready"

    assert health.observe(False, 10.0) == "busy"
    assert health.observe(False, 12.5) == "busy"
    assert health.observe(True, 12.9) == "ready"

    assert health.observe(False, 20.0) == "busy"
    assert health.observe(False, 22.999) == "busy"
    assert health.observe(True, 23.0) == "ready"

    assert health.observe(False, 30.0) == "busy"
    assert health.observe(False, 33.0) == "pause"
    assert health.observe(True, 34.0) == "ready"

    assert health.observe(False, 100.0) == "busy"
    assert health.observe(False, 102.999) == "busy"
    assert health.observe(False, 103.0) == "pause"
    assert health.observe(False, 107.999) == "pause"
    assert health.observe(False, 108.0) == "stalled"
    assert health.observe(False, 115.0) == "stalled"

    assert health.observe(True, 120.0) == "ready"
    assert health.observe(False, 121.0) == "busy"
    assert health.observe(False, 123.999) == "busy"
    assert health.observe(False, 124.0) == "pause"
    assert health.observe(True, 125.0) == "ready"
