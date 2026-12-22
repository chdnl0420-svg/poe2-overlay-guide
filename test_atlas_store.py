import numpy as np

from play_runtime.atlas_store import AtlasStore
from play_runtime.tab_atlas import TabAtlas


def test_atlas_cache(tmp_path):
    store = AtlasStore(tmp_path)
    atlas = TabAtlas()
    atlas.bounds = (992, 980, 1150, 1100)
    atlas.position = (1024, 1024)
    atlas.frames = 8
    atlas.aligned = True
    atlas.set_destination((1100, 1000), 1.0, "frontier")
    atlas.branches.visit((1024, 1024))
    atlas.walls[1010, 1010] = 120
    atlas.trail[1024, 1024] = 255

    assert store.save("zone", "area__123", atlas)

    restored = store.load("zone", "area__123")
    assert restored is not None
    assert restored.bounds == (992, 980, 1150, 1100)
    assert restored.position == (1024, 1024)
    assert restored.frames == 8
    assert np.array_equal(restored.walls, atlas.walls)
    assert np.array_equal(restored.trail, atlas.trail)
    assert restored.walls[1010, 1010] == 120
    assert restored.trail[1024, 1024] == 255
    assert restored.branches.stack == atlas.branches.stack
    assert restored.goal == atlas.goal
    assert restored.goal is not None
    assert restored.aligned is False
    assert restored.pending is None

    assert store.load("zone", "area__999") is None
    assert store.load("other_zone", "area__123") is None
    assert store.load("zone", "") is None
    assert store.load("", "area__123") is None

    npz_files = list(tmp_path.rglob("*.npz"))
    assert npz_files
    for path in npz_files:
        path.write_bytes(b"bad")

    assert store.load("zone", "area__123") is None
