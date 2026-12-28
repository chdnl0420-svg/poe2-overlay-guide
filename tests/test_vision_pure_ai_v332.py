from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from play_runtime import vision_session as vs


def test_pure_vision_ai_default_and_legacy_overrides_removed(tmp_path: Path) -> None:
    assert vs.DEFAULT_PURE_VISION_AI is True
    assert not hasattr(vs, "_allow_local_combat_override")
    assert not hasattr(vs, "_should_attempt_ground_loot_pickup")
    assert not hasattr(vs, "_should_field_explore_walk")

    diag = vs._SessionDiag(tmp_path, preview=False, practice=True)
    snap = diag._build_status_payload_locked()
    assert snap.get("pure_vision_ai") is True
    diag.close()
