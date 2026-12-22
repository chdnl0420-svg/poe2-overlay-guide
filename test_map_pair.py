def test_compose_map_pair():
    import numpy as np
    from play_runtime.poe2_local_reflex_bot import compose_map_pair

    rng = np.random.default_rng(42)
    local = rng.integers(0, 256, (432, 720, 3), dtype=np.uint8)
    local[:20] = 18
    original = local.copy()
    atlas = np.full((103, 103, 3), (30, 140, 250), dtype=np.uint8)
    atlas[51, 51] = (255, 0, 255)

    sync = compose_map_pair(local, atlas, "aligned")
    stale = compose_map_pair(local, atlas, "stale")
    wait = compose_map_pair(local, None, None)

    for result in (sync, stale, wait):
        assert result.shape == (432, 1448, 3)
        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result[:, :720], original)
        assert np.all(result[:, 720:728] == 18)

    np.testing.assert_array_equal(local, original)

    body = sync[20:, 728:]
    expected = np.repeat(np.repeat(atlas, 4, axis=0), 4, axis=1)
    np.testing.assert_array_equal(body[:, 154:566], expected)
    assert np.all(body[:, :154] == 18)
    assert np.all(body[:, 566:] == 18)
    np.testing.assert_array_equal(body[206, 360], [255, 0, 255])
    np.testing.assert_array_equal(stale[20:, 728:], body)
    assert np.all(wait[20:, 728:] == 18)

    headers = [result[:20, 728:] for result in (sync, stale, wait)]
    assert not np.array_equal(headers[0], headers[1])
    assert not np.array_equal(headers[0], headers[2])
    assert not np.array_equal(headers[1], headers[2])


def test_map_panel_layout():
    from play_runtime.poe2_monster_debug_overlay import map_panel_layout

    geoms = [(0, 0, 1920, 1080, 1.0)]
    layout = map_panel_layout((1920, 0, 3840, 1080), geoms)
    assert layout is not None
    x, y, width, height = layout
    assert (width, height) == (1468, 472)
    assert 0 <= x <= 1920 - width
    assert 80 <= y <= 1080 - height

    assert map_panel_layout((0, 0, 1920, 1080), geoms) is None

    geoms = [(0, 0, 1280, 720, 1.0)]
    layout = map_panel_layout((1280, 0, 2560, 720), geoms)
    assert layout is not None
    x, y, width, height = layout
    assert (width, height) == (1178, 386)
    assert 0 <= x <= 1280 - width
    assert 80 <= y <= 720 - height
