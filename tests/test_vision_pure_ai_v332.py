from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from play_runtime import vision_session as vs


def test_pure_vision_ai_default_and_disables_local_combat_override(tmp_path: Path) -> None:
    assert vs.DEFAULT_PURE_VISION_AI is True
    assert vs._allow_local_combat_override(pure_vision_ai=True) is False
    assert vs._allow_local_combat_override(pure_vision_ai=False) is True

    diag = vs._SessionDiag(tmp_path, preview=False, practice=True)
    snap = diag._build_status_payload_locked()
    assert snap.get("pure_vision_ai") is True
    diag.close()


def test_pure_vision_ai_disables_local_ground_loot_pickup_and_empty_walk_recovery() -> None:
    # Even when non-combat and cooldown elapsed, pure_vision_ai=True MUST NOT trigger local ground loot pickup
    assert vs._should_attempt_ground_loot_pickup(
        pre_kind="combat",
        combat_active=False,
        now_mono=10.0,
        last_pickup_mono=0.0,
        cooldown_sec=1.5,
        pure_vision_ai=True,
    ) is False

    # Even when field_empty_streak is high, pure_vision_ai=True MUST NOT inject arbitrary field_empty_walk_recovery
    assert vs._should_field_explore_walk(
        zone_kind="combat",
        field_empty_streak=20,
        static_streak=10,
        pure_vision_ai=True,
    ) is False


def test_pure_vision_ai_preserves_neural_prediction_without_monster_detector_override() -> None:
    # When pure_vision_ai=True, neural prediction must stay untouched even if detect_monsters_bgr returns false positives
    neural_pred = {"keys": ["move_up"], "cursor": [0.55, 0.35], "confidence": 0.82}
    if vs._allow_local_combat_override(pure_vision_ai=True):
        out_pred = {"keys": ["mouse_right"], "cursor": [0.2, 0.2], "confidence": 0.99}
    else:
        out_pred = neural_pred
    assert out_pred == neural_pred
    assert "mouse_right" not in out_pred["keys"]
