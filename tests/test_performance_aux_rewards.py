import pytest

from play_runtime.vision_loot_rl import GroundLootLabel, VisionLootPolicyRL
from play_runtime.vision_hideout_rl import VisionHideoutPolicyRL
from play_runtime.vision_portal_rl import VisionPortalPolicyRL


@pytest.mark.parametrize("policy", [VisionLootPolicyRL, VisionHideoutPolicyRL, VisionPortalPolicyRL])
def test_session_baseline(tmp_path, policy):
    old = policy(tmp_path, model_hash="test")
    old.learns = 42
    old.b[0] = 0.123
    old._save()
    fresh = policy(tmp_path, model_hash="test")
    assert fresh.b == old.b
    assert fresh.snapshot()["learns"] == 0
    fresh._save()
    assert policy(tmp_path, model_hash="test")._prior_counts["learns"] == 42


def test_no_deposit_on_offer_or_close(tmp_path):
    rl = VisionHideoutPolicyRL(tmp_path, model_hash="test")
    for now, slots in [(10, [(0.65, 0.52)]), (12, [])]:
        rl.decide(None, zone_kind="hideout", now_mono=now, stash_open=True,
                  depositable_slots=slots, deterministic=True)
    assert rl.stash_deposits == rl.learns == 0


def test_no_unacknowledged_transfer(tmp_path):
    rl = VisionHideoutPolicyRL(tmp_path, model_hash="test")
    from play_runtime.vision_portal_rl import PortalDetection
    rl.decide(None, zone_kind="hideout", now_mono=10, stash_open=False,
              detected_portal=PortalDetection(0.5, 0.5, 0.9, 500), deterministic=True)
    assert rl.observe_outcome(zone_kind="field", now_mono=11) is None
    assert rl.reentries == rl.learns == 0


def test_disappearance_unknown(tmp_path):
    rl = VisionLootPolicyRL(tmp_path, model_hash="test")
    label = GroundLootLabel(0.52, 0.46, 74, 22, 0.9, 0.03, 0.95, 400)
    rl.decide(None, combat_engaged=False, now_mono=10, detected_labels=[label], deterministic=True)
    assert rl.acknowledge("pickup", now_mono=10.1)
    assert rl.observe_outcome(None, now_mono=11, detected_labels=[]) is None
    assert rl.pickups == rl.learns == 0


def test_wait_and_skip_do_not_train(tmp_path):
    loot = VisionLootPolicyRL(tmp_path, model_hash="test")
    portal = VisionPortalPolicyRL(tmp_path, model_hash="test")
    hideout = VisionHideoutPolicyRL(tmp_path, model_hash="test")
    for policy in (loot, portal, hideout):
        policy.b = [-1, 1]
    label = GroundLootLabel(0.52, 0.46, 74, 22, 0.9, 0.03, 0.95, 400)
    assert loot.decide(None, combat_engaged=False, detected_labels=[label], deterministic=True).action_name == "skip"
    assert portal.decide(None, zone_kind="field", combat_engaged=False, inventory_full=True, deterministic=True).action_type == "wait"
    assert hideout.decide(None, zone_kind="hideout", stash_open=True, deterministic=True).action_type == "wait"
    for policy in (loot, portal, hideout):
        assert policy.learns == policy.decisions == 0
        assert not policy.policy_path.exists()
