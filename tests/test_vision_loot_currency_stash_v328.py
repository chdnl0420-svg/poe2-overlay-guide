from __future__ import annotations

import numpy as np

from play_runtime import vision_io_core as bot
from play_runtime import vision_atlas_mapping as vam
from play_runtime import vision_currency_counter as vcc
from play_runtime import vision_session as vs


def test_inventory_scan_summary_and_currency_counter_observation() -> None:
    # Build synthetic frame with inventory header + 12x5 grid where 55 cells are occupied (<= 6 empty -> inventory_full)
    frame = np.full((576, 960, 3), 8, dtype=np.uint8)
    # Bright gold inventory header region (x=0.77..0.90, y=0.068..0.100) + close X (x=0.972..0.990, y=0.070..0.098)
    frame[40:56, 740:860:2] = (30, 175, 225)
    frame[40:56, 741:860:2] = (20, 95, 130)
    frame[42:54, 935:948:2] = (30, 150, 210)
    # Fill 55 of 60 cells in 12x5 inventory grid (0.684..0.987, 0.561..0.793) with textured items
    gx0, gy0, gx1, gy1 = 0.684, 0.561, 0.987, 0.793
    cw = (gx1 - gx0) / 12.0
    ch = (gy1 - gy0) / 5.0
    rng = np.random.default_rng(123)
    idx = 0
    for r in range(5):
        for c in range(12):
            idx += 1
            if idx <= 55:
                x0 = int(round((gx0 + (c + 0.15) * cw) * 960))
                x1 = int(round((gx0 + (c + 0.85) * cw) * 960))
                y0 = int(round((gy0 + (r + 0.15) * ch) * 576))
                y1 = int(round((gy0 + (r + 0.85) * ch) * 576))
                frame[y0:y1, x0:x1] = rng.integers(25, 230, size=(max(1, y1 - y0), max(1, x1 - x0), 3), dtype=np.uint8)

    summary = vam.scan_inventory_slots_summary(frame)
    assert summary["inventory_open"] is True
    assert summary["empty_count"] <= 6
    assert len(summary["safe_loot_points"]) >= 50
    # Ensure ZERO points inside equipped danger zone (0.678..0.992, 0.105..0.555)
    for sx, sy in summary["safe_loot_points"]:
        assert not (0.678 <= sx <= 0.992 and 0.105 <= sy <= 0.555)

    # CurrencyCounter observes open inventory safely
    cc = vcc.CurrencyCounter()
    delta = cc.observe_inventory_frame(frame, inventory_open=True)
    assert isinstance(delta, float)
    assert isinstance(cc.snapshot(), dict)
