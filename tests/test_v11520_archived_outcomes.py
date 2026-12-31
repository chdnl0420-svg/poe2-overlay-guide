import json
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import pytest

from play_runtime.vision_policy_evidence import private_observation
from play_runtime.vision_reward_net import build_vec_in
from play_runtime.vision_score_scene import Option, _KEYS, _TARGETS, _TYPES, reward_net_action_vec


@pytest.fixture
def archived(tmp_path):
    folder = tmp_path / "batch" / "sample"
    folder.mkdir(parents=True)
    frame = np.full((576, 960, 3), 85, np.uint8)
    for name in ("before.jpg", "after.jpg"):
        assert cv2.imwrite(str(folder / name), frame)
    frame = private_observation(cv2.imread(str(folder / "before.jpg")))
    opt = Option("click", point=(415, 374), duration=.4)
    action = reward_net_action_vec(frame, opt, dead_hideout_portal=True)
    action[len(_TYPES) + len(_KEYS) + _TARGETS.index("activate")] = 1
    action[39] += 1 / 510
    vector = build_vec_in(action, "atlas").tolist()
    meta = dict(zone="HideoutShrine:1", screen="atlas", action="click/activate",
                point=[415, 374], coord_space="960x576")
    record = dict(sample_id="sample", action_meta=meta, vec_64=vector)
    (folder / "sample.json").write_text(json.dumps(record))
    row = dict(session_id="batch", sample_id="sample", source_kind="online_audit",
               zone=meta["zone"], kind="atlas", actions=[meta["action"]],
               cursor=[415 / 960, 374 / 576], vec_64=vector, action_56=action.tolist(),
               before_path=str(folder / "before.jpg"), after_path=str(folder / "after.jpg"))
    return tmp_path, row, frame, opt


def test_archived_target_is_checked_and_permutations_use_only_original_telemetry(archived):
    from tools.archived_outcomes import verified_archived_vectors

    root, row, frame, opt = archived
    row["map_overtime"] = False
    observed, plausible = verified_archived_vectors(root, row, frame, opt)
    expected = build_vec_in(reward_net_action_vec(frame, opt, dead_hideout_portal=True), "atlas")
    np.testing.assert_array_equal(observed, expected)
    assert set(map(tuple, plausible[:, 52:56])) == set(product((0, 1), repeat=4))
    np.testing.assert_array_equal(plausible[:, :52], np.tile(expected[:52], (16, 1)))
    np.testing.assert_array_equal(plausible[:, 56:], np.tile(expected[56:], (16, 1)))

    path = Path(row["before_path"]).with_name("sample.json")
    record = json.loads(path.read_bytes())
    record["action_meta"].update(dead_hideout_portal=True, map_overtime=False)
    path.write_text(json.dumps(record))
    _, plausible = verified_archived_vectors(root, row, frame, opt)
    assert set(map(tuple, plausible[:, 52:56])) == {(s, 1, c, 0) for s, c in product((0, 1), repeat=2)}


@pytest.mark.parametrize("operation", ["click/activate", "hover/unread", "transfer/stone"])
def test_guided_evidence_reconstructs_without_old_target_reward_bits(archived, operation):
    from tools.align_v265_outcomes import observed_option
    from tools.archived_outcomes import verified_archived_vectors
    root, row, frame, old = archived
    kind, label = operation.split("/")
    opt = Option(kind, point=old.point, label=label, duration=.58)
    action = reward_net_action_vec(frame, opt)
    vector = build_vec_in(action, row["kind"]).tolist()
    path = Path(row["before_path"]).with_name("sample.json")
    record = json.loads(path.read_bytes())
    record["action_meta"].update(action=operation, selection_mode="observed_choices",
                                 observed_target=[label, *opt.point])
    record["vec_64"] = vector
    path.write_text(json.dumps(record))
    row.update(actions=[operation], action_56=action.tolist(), vec_64=vector)
    reconstructed = observed_option(row)
    assert reconstructed is not None
    assert verified_archived_vectors(root, row, frame, reconstructed) is None
    accepted = verified_archived_vectors(root, row, frame, reconstructed, exact_input_verified=True)
    assert accepted is not None
    np.testing.assert_array_equal(accepted[0], vector)
    assert verified_archived_vectors(root, dict(row, actions=["click/node"]), frame, reconstructed) is None
    record["action_meta"]["action"] = "click/node"
    path.write_text(json.dumps(record))
    altered = dict(row, actions=["click/node"])
    assert verified_archived_vectors(root, altered, frame, observed_option(altered), exact_input_verified=True) is None


@pytest.mark.parametrize("change", [
    {"sample_id": "other"}, {"session_id": "other"}, {"zone": "MapOther:1"},
    {"kind": "field"}, {"actions": ["click/node"]}, {"cursor": [.5, .5]},
    {"dead_hideout_portal": False}, {"map_overtime": 0},
])
def test_archived_conflicting_action_context_and_identity_are_rejected(archived, change):
    from tools.archived_outcomes import verified_archived_vectors

    root, row, frame, opt = archived
    assert verified_archived_vectors(root, dict(row, **change), frame, opt) is None


def test_archived_requires_matching_original_images_and_original_vector(archived):
    from tools.archived_outcomes import verified_archived_vectors

    root, row, frame, opt = archived
    assert verified_archived_vectors(root, dict(row, after_path=row["before_path"]), frame, opt) is None
    assert verified_archived_vectors(root, row, np.zeros_like(frame), opt) is None
    native = Path(row["before_path"]).with_name("sample.json")
    original = json.loads(native.read_bytes())
    index = len(_TYPES) + len(_KEYS) + _TARGETS.index("activate")
    for field, value in ((index, 0), (39, .99), (52, .4)):
        altered = row["action_56"].copy()
        altered[field] = value
        vector = build_vec_in(altered, "atlas").tolist()
        changed = dict(row, action_56=altered, vec_64=vector)
        assert verified_archived_vectors(root, changed, frame, opt) is None
        native.write_text(json.dumps(dict(original, vec_64=vector)))
        assert verified_archived_vectors(root, changed, frame, opt) is None
        native.write_text(json.dumps(original))
    Path(row["after_path"]).write_bytes(b"not an image")
    assert verified_archived_vectors(root, row, frame, opt) is None


def test_captured_action_time_machine_and_explicit_session_bind_the_sample(archived):
    from tools.archived_outcomes import verified_archived_vectors

    root, row, frame, opt = archived
    path = Path(row["before_path"]).with_name("sample.json")
    record = json.loads(path.read_bytes())
    record["machine"] = "recorder"
    record["action_meta"].update(captured=123.5, session_id="explicit")
    path.write_text(json.dumps(record))
    row.update(machine="recorder", captured=123.5)
    assert verified_archived_vectors(root, row, frame, opt) is None
    row["session_id"] = "explicit"
    assert verified_archived_vectors(root, row, frame, opt) is not None
    for change in (dict(machine="elsewhere"), dict(captured=124.5), dict(zone_name="MapOther:1")):
        assert verified_archived_vectors(root, dict(row, **change), frame, opt) is None
