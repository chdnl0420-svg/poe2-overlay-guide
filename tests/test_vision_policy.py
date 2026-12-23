import json
import os
import hashlib
import pytest

import numpy as np
import torch

from play_runtime import vision_policy as vp


def test_exam_retry_and_duplicates(tmp_path):
    root = tmp_path / "training"
    for i in range(3):
        folder = root / "sessions" / str(i)
        (folder / "frames").mkdir(parents=True)
        (folder / "frames/a.jpg").write_bytes(bytes([i]))
        manifest = folder / "manifest.jsonl"
        manifest.write_text(json.dumps(dict(frame="frames/a.jpg", actions=[], t=0)))
        os.utime(manifest, (100+i, 100+i))
    _, train, val, hashes = vp._exam_split(root, None)
    assert hashes == {hashlib.sha256(bytes([2])).hexdigest()}
    assert folder not in train
    with pytest.raises(ValueError, match="No valid"):
        vp._extract([folder], None, "cpu", excluded=hashes)
    manifest.write_text(json.dumps(dict(frame="frames/a.jpg", actions=[], t=0, reward=1)))
    assert not vp._extract([folder], None, "cpu", feedback=True, excluded=hashes)
    os.utime(manifest, (1, 1))
    _, train, val, _ = vp._exam_split(root, None)
    assert folder not in train and all(p.name != "2" for p in val)
    (root / "vision_exam/sessions/2/frames/a.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        vp._exam_split(root, None)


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


def test_resume_split(tmp_path):
    for name in "abcdefg":
        folder = tmp_path / "sessions" / name
        folder.mkdir(parents=True)
        (folder / "manifest.jsonl").touch()
    train, val = vp._split(tmp_path, dict(train_sessions=["g"], validation_sessions=["a"]))
    assert len(train) == 5 and len(val) == 2
    assert "g" in {p.name for p in train} and "a" in {p.name for p in val}
    frozen = [tmp_path / "exam" / "b"]
    train, val = vp._split(tmp_path, dict(train_sessions=["g"], validation_sessions=["a"]), frozen)
    assert {p.name for p in train} == set("gcdef")
    assert [p.name for p in val] == ["a"]
    train, val = vp._split(tmp_path, dict(train_sessions=["g"], validation_sessions=["b"]), frozen)
    assert {p.name for p in train} == set("gacdef")
    assert val == frozen


def test_expand_preserves_predictions():
    old = vp._MotionHead(["move_up", "dodge"])
    new = vp._expand(old, ["move_up", "dodge"], ["dodge", "mouse_right", "move_up"])
    x = torch.randn(1, 3, vp.DIM + vp._FLOW)
    torch.testing.assert_close(old(x)[0], new(x)[0][..., [2, 0, 3, 4]])


def test_signed_feedback_only_chosen():
    logits = torch.zeros(3, 2, requires_grad=True)
    vp._reward_loss(logits, torch.tensor([[1., 0.]] * 3),
                    torch.tensor([1., -.5, 0.])).backward()
    assert logits.grad[0, 0] < 0 < logits.grad[1, 0]
    assert not logits.grad[:, 1].any() and not logits.grad[2].any()


def test_feedback_exclusions(tmp_path):
    (tmp_path / "frames").mkdir()
    (tmp_path / "frames/a.jpg").touch()
    rows = [dict(frame="frames/a.jpg", actions=actions, t=i, reward=reward)
            for i, (actions, reward) in enumerate([
                ([], 1), (["dodge", "skill_2"], 1), (["dodge"], -.4),
                (["dodge"], 0), (["dodge"], None), (["dodge"], True), (["dodge"], 2)])]
    (tmp_path / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)))
    assert not vp._rows(tmp_path)
    parsed = vp._rows(tmp_path, feedback=True)
    assert len(parsed) == 4
    data = [(torch.zeros(4, 1), [r[2] for r in parsed], torch.tensor([r[3] for r in parsed]))]
    _, _, rewards = vp._auxiliary(data, ["dodge"])
    assert rewards.count_nonzero() == 1 and rewards[0, 2].item() == pytest.approx(-.4)


def test_prior_pair(tmp_path, monkeypatch):
    folder = tmp_path / "vision-policy"
    folder.mkdir()
    path = folder / "candidate.pt"
    monkeypatch.setattr(vp, "_encoder", lambda pretrained: torch.nn.Identity())
    torch.save(dict(keys=["dodge"], encoder={}, head=vp._MotionHead(["dodge"]).state_dict()), path)
    report = dict(train_sessions=["a"], validation_sessions=["b"],
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (folder / "metrics.json").write_text(json.dumps(report))
    assert vp._prior(tmp_path / "training")[0].keys == ["dodge"]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        vp._prior(tmp_path / "training")


def test_regression_each_gate():
    old = dict(active_accuracy=.9, attack_precision=.9, attack_recall=.9,
               dodge_recall=.9, cursor_error=.1)
    assert not vp._regressed(old, old)
    for key in old:
        assert vp._regressed(old, {**old, key: .2 if key == "cursor_error" else .8})


def test_only_judged_feedback(tmp_path):
    for name in ("raw", "api_batch"):
        folder = tmp_path / "vision_feedback" / name
        folder.mkdir(parents=True)
        (folder / "manifest.jsonl").touch()
    assert vp._folders(tmp_path, "vision_feedback") == [folder]
