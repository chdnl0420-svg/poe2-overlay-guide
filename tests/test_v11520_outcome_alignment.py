import numpy as np

from tools.align_v265_outcomes import observed_option, validation_session
from play_runtime.vision_score_scene import Option


def record(action, cursor=(.25,.5)):
    vec = np.zeros(56)
    vec[38] = .225
    return {"actions":[action],"cursor":cursor,"action_56":vec.tolist()}


def test_recorded_pointer_keeps_observed_position_and_kind():
    assert observed_option(record("click/device")) == Option("click",point=(240,288),label="device",duration=.45)
    assert observed_option(record("transfer/stone")) == Option("transfer",point=(240,288),label="stone",duration=.45)
    assert observed_option(record("click",None)) is None
    assert observed_option(record("click",(-.1,.5))) is None
    assert observed_option(record("pay_currency_auto")) is None


def test_movement_preserves_the_recorded_hold_duration_and_session_split():
    row = record("move_down+move_left",None)
    row["action_56"][38] = .725
    opt = observed_option(row)
    assert opt.keys == ("move_down","move_left") and opt.duration == 1.45 and not opt.point
    labels = [validation_session(f"session_{i}") for i in range(40)]
    assert any(labels) and not all(labels)
    assert labels == [validation_session(f"session_{i}") for i in range(40)]

def test_overlapping_after_image_excludes_training_transition():
    from tools.align_v265_outcomes import independent_split
    rows = [("train",b"a",b"shared"),("train",b"b",b"c"),("hold",b"shared",b"d")]
    keep, held = independent_split(rows, lambda sid: sid == "hold")
    assert keep == [1,2] and held.tolist() == [False,True]


def test_reward_input_must_describe_same_observed_key_point_and_zone():
    from play_runtime.vision_reward_net import build_vec_in
    from play_runtime.vision_score_scene import reward_net_action_vec
    from tools.align_v265_outcomes import validated_reward_vector
    row = record("transfer")
    frame = np.zeros((576,960,3),np.uint8)
    opt = observed_option(row)
    base = reward_net_action_vec(frame,opt)
    row.update(kind="atlas",action_56=base.tolist(),vec_64=build_vec_in(base,"atlas").tolist(),
               dead_hideout_portal=False,need_waystone_supply=False,map_cleared=False,map_overtime=False)
    assert validated_reward_vector(row,frame,opt) is not None
    row["vec_64"][0] = 1.
    assert validated_reward_vector(row,frame,opt) is None
    row["vec_64"] = build_vec_in(base,"field").tolist()
    assert validated_reward_vector(row,frame,opt) is None

def test_validation_scene_cannot_appear_as_training_previous_frame():
    from tools.align_v265_outcomes import independent_split

    rows = [("train", b"A", b"B"), ("train", b"B", b"C", b"A"),
            ("hold", b"Z", b"Q", b"A"), ("train", b"K", b"L")]
    kept, held = independent_split(rows, lambda session: session == "hold")
    assert kept == [2, 3]
    assert held.tolist() == [True, False]


def test_reward_uses_full_observed_action_and_independently_recorded_context():
    from play_runtime.vision_reward_net import build_vec_in
    from play_runtime.vision_score_scene import reward_net_action_vec
    from tools.align_v265_outcomes import validated_reward_vector

    row = record("click")
    opt = observed_option(row)
    before = np.full((576, 960, 3), 64, np.uint8)
    original = reward_net_action_vec(before, opt, map_cleared=True)
    row.update(kind="field", dead_hideout_portal=False, need_waystone_supply=False,
               map_cleared=True, map_overtime=False)

    def records(vector):
        return dict(row, action_56=vector.tolist(), vec_64=build_vec_in(vector, "field").tolist())

    for column in (22, 39, 54):
        different = original.copy()
        different[column] = 1. - different[column]
        assert validated_reward_vector(records(different), before, opt) is None
    missing = records(original)
    del missing["need_waystone_supply"]
    assert validated_reward_vector(missing, before, opt) is None
    compressed = original.copy()
    compressed[40] += 1. / 510.
    actual = validated_reward_vector(records(compressed), before, opt)
    np.testing.assert_allclose(actual, build_vec_in(original, "field"), atol=1.e-7)

def test_unknown_telemetry_must_preserve_direction_of_visual_outcome():
    from tools.align_v265_outcomes import reward_interval

    class Net:
        def forward(self, img, vec):
            return vec[0], .25

    vecs = np.zeros((2,64),np.float32)
    vecs[:,0] = [-.7, 2.]
    assert reward_interval(Net(), None, vecs) is None
    vecs[:,0] = [2., 1.]
    assert reward_interval(Net(), None, vecs) == (1., 2.)
    vecs[:,0] = [-2., -1.]
    assert reward_interval(Net(), None, vecs) == (-2., -1.)
    assert reward_interval(Net(), None, vecs[:1]) == (-2., -2.)
    vecs[1,0] = np.nan
    assert reward_interval(Net(), None, vecs) is None


def test_uncertain_state_has_one_loss_per_observation():
    import torch
    from tools.align_v265_outcomes import context_loss

    predicted = torch.tensor([0., 4., 2.], requires_grad=True)
    owners = torch.tensor([0, 0, 1])
    bounds = torch.tensor([1., 2.])
    loss = context_loss(predicted, owners, bounds, bounds)
    assert loss.item() == 1.25
    loss.backward()
    assert predicted.grad.tolist() == [0., .5, 0.]

def test_complete_looking_telemetry_requires_original_capture(tmp_path, monkeypatch):
    import json

    import pytest
    from tools import align_v265_outcomes as alignment
    from play_runtime.vision_reward_net import build_vec_in
    from play_runtime.vision_score_scene import reward_net_action_vec

    class LocalNet:
        def forward(self, inputs, action):
            return 1., .1

    image = np.zeros((576,960,3),np.uint8)
    source = tmp_path / "source"
    source.mkdir()
    before = source / "before.jpg"
    after = source / "after.jpg"
    import cv2
    assert cv2.imwrite(str(before), image) and cv2.imwrite(str(after), image)
    row = record("click")
    opt = observed_option(row)
    v = reward_net_action_vec(image, opt)
    row.update(kind="hideout", zone="HideoutShrine:1", source_kind="online_audit", sample_id="source",
               session_id="manufactured", transition_id="A", before_path=str(before), after_path=str(after),
               dead_hideout_portal=False, need_waystone_supply=False, map_cleared=False, map_overtime=False,
               action_56=v.tolist(), vec_64=build_vec_in(v,"hideout").tolist())
    audits = tmp_path / "audits.jsonl"
    audits.write_text(json.dumps(row), encoding="utf-8")
    reward = tmp_path / "reward.npz"
    reward.write_bytes(b"fixture")
    monkeypatch.setattr(alignment.VisionRewardNet,"load",lambda path: LocalNet())
    with pytest.raises(ValueError,match="no independent audit evidence"):
        alignment.prepare(audits,tmp_path,reward,tmp_path)
