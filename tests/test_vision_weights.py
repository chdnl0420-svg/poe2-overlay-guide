import hashlib
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from play_runtime import vision_policy as vp


@pytest.mark.parametrize("manual", [False, True])
def test_only_manual_training_reads_grades(tmp_path, monkeypatch, manual):
    reads, calls = [], []
    groups = [[tmp_path / "sessions" / name] for name in ("train", "validation")]
    monkeypatch.setattr(vp, "_prior", lambda root: (None, None))
    monkeypatch.setattr(vp, "_exam_split", lambda *args: (None, *groups, {"frozen"}))
    monkeypatch.setattr(vp, "_teacher_weights", lambda root: reads.append(root) or {"hash": 2.})
    monkeypatch.setattr(vp, "_encoder", lambda _: torch.nn.Linear(1, 1))
    monkeypatch.setattr(vp, "_device", lambda _: "cpu")
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "manual_seed", lambda _: None)
    monkeypatch.setattr(vp, "_fit", lambda *args, **kwargs: None)
    monkeypatch.setattr(vp, "_auxiliary", lambda *args: None)

    class AtValidation(Exception):
        pass

    def extract(folders, *args, **kwargs):
        calls.append(kwargs.get("weights"))
        if folders == groups[1]:
            raise AtValidation
        return []

    monkeypatch.setattr(vp, "_extract", extract)
    with pytest.raises(AtValidation):
        vp.train(tmp_path, tmp_path, "cpu", **({"teacher": True} if manual else {}))
    assert reads == ([tmp_path] if manual else [])
    assert calls == [{"hash": 2.} if manual else None, None, None]


def test_weight_file_validation(tmp_path):
    path = tmp_path / "vision_teacher_weights.json"
    assert vp._teacher_weights(tmp_path) == {}
    path.write_text("{")
    assert vp._teacher_weights(tmp_path) == {}
    path.write_text(json.dumps({"a"*64: 6, "b"*64: True, "c"*64: 7, "bad": 2}))
    assert vp._teacher_weights(tmp_path) == {"a"*64: 6.}


def test_hash_alignment_and_padding(tmp_path, monkeypatch):
    monkeypatch.setattr(vp, "_features", lambda net, frames, device: torch.zeros(len(frames), 1))
    monkeypatch.setattr(vp, "_motion", lambda frame, prev: (torch.zeros(1), None))
    (tmp_path / "frames").mkdir()
    hashes = []
    with (tmp_path / "manifest.jsonl").open("w") as stream:
        for i in range(4):
            rel = f"frames/frame_{i:08d}.jpg"
            raw = vp.cv2.imencode(".jpg", vp.np.full((576, 960, 3), i, vp.np.uint8))[1].tobytes()
            if i == 1:
                raw = b"invalid"
            hashes.append(hashlib.sha256(raw).hexdigest())
            (tmp_path / rel).write_bytes(raw)
            stream.write(json.dumps(dict(frame=rel, t=i, actions=["dodge"])) + "\n")
    for weights, expected in [(None, 1.), (dict.fromkeys(hashes[1:], 5.), 5.)]:
        data = vp._extract([tmp_path], None, None, excluded={hashes[2]}, weights=weights)
        assert data[0][1].timestamps == [0, 3]
        assert vp._chunks(data, ["dodge"], weighted=True)[-1].tolist() == [[1., expected] + [0.]*30]


def test_weight_scales_both_action_and_aim_gradients(monkeypatch):
    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output = torch.nn.Parameter(torch.zeros(1, 32, 3))

        def forward(self, features, state):
            return self.output, state

    labels = vp._Labels()
    labels.extend([["mouse_left"]]*2)
    labels.weights.extend([.5, 3.])
    model = Probe()
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self: None)
    vp._fit([(torch.zeros(2, 1), labels, torch.zeros(2, 2))], ["mouse_left"], model)
    grad = model.output.grad[0]
    assert grad[0].ne(0).all()
    torch.testing.assert_close(grad[1], 6 * grad[0])
    assert not grad[2:].any()
