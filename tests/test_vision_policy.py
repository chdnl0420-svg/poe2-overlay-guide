import json
import os

import numpy as np
import torch

from play_runtime import vision_policy as vp


def test_sessions_and_rows(tmp_path):
    for i in reversed(range(6)):
        folder = tmp_path / "sessions" / str(i)
        (folder / "frames").mkdir(parents=True)
        (folder / "frames/a.jpg").write_bytes(b"x")
        manifest = folder / "manifest.jsonl"
        manifest.write_text("\n".join(json.dumps(dict(frame=name, actions=keys, t=t,
                                                     segment=1, cursor=None))
                                      for t, name, keys in [
                                          (2, "frames/a.jpg", ["move_up", "mouse_right"]),
                                          (1, "frames/a.jpg", []),
                                          (3, "../0/frames/a.jpg", ["dodge"])]))
        os.utime(manifest, (100+i, 100+i))
    train, test = vp._split(tmp_path)
    assert [p.name for p in train] == list("0123")
    assert [p.name for p in test] == ["4", "5"]
    assert [r[2] for r in vp._rows(train[0])] == [[], ["mouse_right", "move_up"]]


def test_mask_and_temporal_reset(tmp_path, monkeypatch):
    frame = np.zeros((576, 960, 3), np.uint8)
    before = vp._pixels(frame)
    frame[245:, :435] = 255
    assert torch.equal(before, vp._pixels(frame))
    assert frame[-1, 0, 0] == 255
    monkeypatch.setattr(vp, "_encoder", lambda pretrained: torch.nn.Identity())
    monkeypatch.setattr(vp, "_features", lambda *args: torch.ones(1, vp.DIM))
    model = vp._Head(2)
    with torch.no_grad():
        model.out.bias[:2].fill_(10)
    path = tmp_path / "candidate.pt"
    torch.save(dict(keys=["move_left", "skill_5"], head=model.state_dict(),
                    encoder={}), path)
    policy = vp.VisionPolicy(path, "cpu")
    first = policy.predict(frame)
    assert first["keys"] == ["move_left", "skill_5"]
    assert all(0 <= x <= 1 for x in first["cursor"] + [first["confidence"]])
    policy.predict(frame)
    policy.reset()
    assert policy.predict(frame) == first


def test_gate_requires_evidence():
    keys = ["mouse_right", "dodge"]
    truth = torch.ones(100, 2)
    aim = torch.zeros_like(truth)
    assert vp._metrics(keys, truth, truth, aim, aim, ["dodge"])["promoted"]
    assert not vp._metrics(keys, truth, truth, aim, aim + .5, ["dodge"])["promoted"]
    truth[:, 1] = 0
    assert not vp._metrics(keys, truth, truth, aim, aim, [])["promoted"]
    report = vp._metrics(keys, truth, truth * 0, aim, aim, [])
    assert report["predicted_active"] == report["predicted_attacks"] == 0


def test_causal_motion_and_mask():
    frame = np.random.default_rng(1).integers(256, size=(576, 960, 3), dtype=np.uint8)
    first, previous = vp._motion(frame, None)
    assert not first.any()
    current = np.roll(frame, (4, -8), axis=(0, 1))
    flow, _ = vp._motion(current, previous)
    dx, dy, confidence = flow.reshape(-1, 3).median(0).values
    assert dx < 0 < dy and confidence > 0
    current[245:, :435] = 0
    torch.testing.assert_close(vp._motion(current, previous)[0], flow)


def test_diagonal_without_opposing_keys():
    keys = ["move_left", "move_right", "move_down", "move_up", "dodge"]
    assert vp._decode(keys, torch.tensor([[2., 3., 4., 1., 1.]])).tolist() == [
        [False, True, True, False, True]]


def test_motion_checkpoint_reset(tmp_path, monkeypatch):
    monkeypatch.setattr(vp, "_encoder", lambda pretrained: torch.nn.Identity())
    monkeypatch.setattr(vp, "_features", lambda *args: torch.zeros(1, vp.DIM))
    keys = ["move_up", "mouse_right", "dodge"]
    path = tmp_path / "candidate.pt"
    torch.save(dict(keys=keys, encoder={}, head=vp._MotionHead(keys).state_dict()), path)
    policy = vp.VisionPolicy(path, "cpu")
    frame = np.random.default_rng(2).integers(256, size=(576, 960, 3), dtype=np.uint8)
    initial = policy.predict(frame)
    policy.predict(np.roll(frame, 8, axis=1))
    assert policy.previous is not None
    policy.reset()
    assert policy.previous is None and policy.state is None
    assert policy.predict(frame) == initial


def test_mixed_chunks_cover_each_frame_once():
    data = [(torch.full((n, 1), i), [[]] * n, torch.zeros(n, 2))
            for i, n in enumerate([1, 65, 3])]
    x, _, _, valid = vp._chunks(data, ["dodge"])
    assert x.shape[1] == 32
    assert x[valid].flatten().bincount().tolist() == [1, 65, 3]
    assert all(len(row[mask].unique()) == 1 for row, mask in zip(x, valid))
