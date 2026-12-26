from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from play_runtime import vision_atlas_mapping as vam
from play_runtime import vision_session as vs


def test_field_return_portal_detected_without_triggering_map_activated() -> None:
    frame = np.full((576, 960, 3), 25, dtype=np.uint8)
    # Draw bright glowing blue return portal in center field region
    cv2.ellipse(frame, (480, 260), (26, 48), 0, 0, 360, (240, 175, 45), -1)
    obs = vam.build_atlas_observation_from_frame(
        frame, zone_kind="combat", goal_text="아틀라스 매핑"
    )
    assert obs.return_portal_point is not None
    assert obs.map_activated is False


def test_return_to_hideout_waits_5s_grace_and_1s_retry_interval(tmp_path: Path) -> None:
    ctrl = vam.AtlasMappingController(tmp_path)
    ctrl.sync_direct_field_start(now=100.0)
    # Trigger RETURN_TO_HIDEOUT at t=100.0
    dec0 = ctrl.step(
        vam.AtlasObservation(
            zone_kind="combat",
            goal_text="아틀라스 매핑",
            map_completed=True,
            now=100.0,
        )
    )
    assert ctrl.state == vam.AtlasState.RETURN_TO_HIDEOUT
    assert dec0.action == "open_return_portal"

    # 20 rapid frames within 4.5 seconds -> MUST stay RETURN_TO_HIDEOUT (0 retries, never stopped!)
    for i in range(1, 21):
        dec = ctrl.step(
            vam.AtlasObservation(
                zone_kind="combat",
                goal_text="아틀라스 매핑",
                return_portal_point=None,
                now=100.0 + i * 0.2,
            )
        )
        assert ctrl.state == vam.AtlasState.RETURN_TO_HIDEOUT
        assert dec.blocked_reason == "awaiting_return_portal_spawn"

    # After 5.0s, rapid frames within <1.0s only count 1 retry, not instant max_retries stop
    for i in range(6):
        ctrl.step(
            vam.AtlasObservation(
                zone_kind="combat",
                goal_text="아틀라스 매핑",
                return_portal_point=None,
                now=105.5 + i * 0.1,
            )
        )
    assert ctrl.state == vam.AtlasState.RETURN_TO_HIDEOUT


def test_direct_field_start_suppresses_auto_return_to_hideout(tmp_path: Path) -> None:
    ctrl_direct = vam.AtlasMappingController(tmp_path / "direct")
    ctrl_direct.sync_direct_field_start(now=1.0)
    assert vs._should_trigger_atlas_hunt_return(ctrl_direct) is False

    ctrl_atlas = vam.AtlasMappingController(tmp_path / "atlas")
    ctrl_atlas._state = vam.AtlasState.HUNTING_IN_MAP
    ctrl_atlas._last_reason = "entered_field_zone"
    assert vs._should_trigger_atlas_hunt_return(ctrl_atlas) is True


def test_should_attempt_ground_loot_pickup_allows_moving_non_combat() -> None:
    assert vs._should_attempt_ground_loot_pickup(
        pre_kind="combat", combat_active=False, now_mono=10.0, last_pickup_mono=8.0, cooldown_sec=1.5
    ) is True
    assert vs._should_attempt_ground_loot_pickup(
        pre_kind="combat", combat_active=True, now_mono=10.0, last_pickup_mono=8.0, cooldown_sec=1.5
    ) is False
    assert vs._should_attempt_ground_loot_pickup(
        pre_kind="combat", combat_active=False, now_mono=10.0, last_pickup_mono=9.2, cooldown_sec=1.5
    ) is False
    assert vs._should_attempt_ground_loot_pickup(
        pre_kind="hideout", combat_active=False, now_mono=10.0, last_pickup_mono=0.0, cooldown_sec=1.5
    ) is False
