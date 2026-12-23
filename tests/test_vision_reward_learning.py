import hashlib
import json
import os

import cv2
import numpy as np
import pytest
import torch

from play_runtime import vision_policy as vp


def _jpg_bytes(seed, size=(576, 960, 3)):
    img = np.zeros(size, dtype=np.uint8)
    img[20:36, 20:36] = [(seed * 37) % 256, (seed * 73 + 11) % 256, (seed * 19 + 5) % 256]
    return cv2.imencode(".jpg", img)[1].tobytes()


def _write_human_session(root, name, rows, mtime=100, seed=1, shared_bytes=None):
    folder = root / "sessions" / name
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    lines = []
    digests = []
    for i, row in enumerate(rows):
        rel = f"frames/h_{i:04d}.jpg"
        if shared_bytes is not None and i in shared_bytes:
            raw = shared_bytes[i]
        else:
            raw = _jpg_bytes(seed * 100 + i + len(name))
        (folder / rel).write_bytes(raw)
        digests.append(hashlib.sha256(raw).hexdigest())
        item = dict(t=float(i) * 0.1, frame=rel, actions=list(row["actions"]), segment=1)
        if "cursor" in row:
            item["cursor"] = row["cursor"]
        lines.append(json.dumps(item))
    manifest = folder / "manifest.jsonl"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf8")
    os.utime(manifest, (mtime, mtime))
    return folder, digests


def _write_feedback_batch(root, name, rows, mtime=200, seed=1, shared_bytes=None):
    folder = root / "vision_feedback" / name
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    lines = []
    digests = []
    for i, row in enumerate(rows):
        rel = f"frames/fb_{i:04d}.jpg"
        if shared_bytes is not None and i in shared_bytes:
            raw = shared_bytes[i]
        else:
            raw = _jpg_bytes(seed * 200 + i + len(name) * 7)
        (folder / rel).write_bytes(raw)
        digests.append(hashlib.sha256(raw).hexdigest())
        item = dict(
            t=float(i) * 0.1,
            frame=rel,
            actions=list(row["actions"]),
            reward=row["reward"],
            segment=row.get("segment", 1),
        )
        if "cursor" in row:
            item["cursor"] = row["cursor"]
        lines.append(json.dumps(item))
    manifest = folder / "manifest.jsonl"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf8")
    os.utime(manifest, (mtime, mtime))
    return folder, digests


def test_rows_accepts_negative_opportunity_only_in_feedback_and_never_in_human(tmp_path):
    for sentinel in ("idle_attack", "idle_evade", "idle_move"):
        assert vp.ACTION.fullmatch(sentinel) is None

    folder = tmp_path / "batch"
    (folder / "frames").mkdir(parents=True)
    (folder / "frames/a.jpg").write_bytes(_jpg_bytes(1))

    human_rows = [
        dict(t=0.1, frame="frames/a.jpg", actions=["idle_attack"], cursor=None, segment=1),
        dict(t=0.2, frame="frames/a.jpg", actions=["idle_evade"], cursor=None, segment=1),
        dict(t=0.3, frame="frames/a.jpg", actions=["idle_move"], cursor=None, segment=1),
        dict(t=0.4, frame="frames/a.jpg", actions=["dodge"], cursor=[0.5, 0.5], segment=1),
    ]
    (folder / "manifest.jsonl").write_text("\n".join(map(json.dumps, human_rows)), encoding="utf8")
    parsed_human = vp._rows(folder, feedback=False)
    assert [r[2] for r in parsed_human] == [["dodge"]]

    fb_rows = [
        dict(t=1.0, frame="frames/a.jpg", actions=["idle_attack"], cursor=None, reward=-1.0, segment=1),
        dict(t=1.1, frame="frames/a.jpg", actions=["idle_evade"], cursor=None, reward=-0.5, segment=1),
        dict(t=1.2, frame="frames/a.jpg", actions=["idle_move"], cursor=None, reward=-0.25, segment=1),
        dict(t=1.3, frame="frames/a.jpg", actions=["idle_attack"], cursor=None, reward=0.0, segment=1),
        dict(t=1.4, frame="frames/a.jpg", actions=["idle_attack"], cursor=None, reward=0.8, segment=1),
        dict(t=1.5, frame="frames/a.jpg", actions=["idle_evade"], cursor=None, reward=-1.2, segment=1),
        dict(t=1.6, frame="frames/a.jpg", actions=["idle_move"], cursor=None, reward=False, segment=1),
        dict(t=1.7, frame="frames/a.jpg", actions=["idle_attack"], cursor=[0.5, 0.5], reward=-1.0, segment=1),
        dict(t=1.8, frame="frames/a.jpg", actions=["idle_attack"], cursor=[], reward=-1.0, segment=1),
        dict(t=1.9, frame="frames/a.jpg", actions=["idle_attack", "dodge"], cursor=None, reward=-1.0, segment=1),
        dict(t=2.0, frame="frames/a.jpg", actions=["idle_attack", "idle_evade"], cursor=None, reward=-1.0, segment=1),
        dict(t=2.1, frame="frames/a.jpg", actions=["idle_attack", "idle_attack"], cursor=None, reward=-1.0, segment=1),
        dict(t=2.2, frame="frames/a.jpg", actions=["idle_other"], cursor=None, reward=-1.0, segment=1),
        dict(t=2.3, frame="frames/a.jpg", actions=["dodge"], cursor=[0.4, 0.4], reward=1.0, segment=1),
    ]
    (folder / "manifest.jsonl").write_text("\n".join(map(json.dumps, fb_rows)), encoding="utf8")
    parsed_fb = vp._rows(folder, feedback=True)
    assert [(r[0], r[2], r[3][0]) for r in parsed_fb] == [
        (1.0, ["idle_attack"], -1.0),
        (1.1, ["idle_evade"], -0.5),
        (1.2, ["idle_move"], -0.25),
        (2.3, ["dodge"], 1.0),
    ]

    bad_ckpt = tmp_path / "bad_sentinel.pt"
    torch.save(dict(keys=["dodge", "idle_attack"], encoder={}, head={}), bad_ckpt)
    with pytest.raises(ValueError, match="vocabulary"):
        vp.VisionPolicy(bad_ckpt, "cpu")


def test_opportunity_gradients_target_relevant_group_only_without_key_spam():
    keys = ["dodge", "mouse_right", "move_up", "move_down", "move_left", "move_right", "skill_1"]
    labels = vp._Labels()
    labels.extend([
        ["idle_attack"],
        ["idle_evade"],
        ["idle_move"],
        ["dodge"],
        ["mouse_right"],
    ])
    values = torch.tensor([
        [-1.0, 0.0],
        [-0.5, 0.0],
        [-1.0, 0.0],
        [1.0, 0.0],
        [-0.5, 0.0],
    ], dtype=torch.float32)
    aux = vp._auxiliary([(torch.zeros(5, 1), labels, values)], keys)
    assert aux is not None
    x, chosen, rewards = aux
    opp = getattr(aux, "opportunity", None)
    assert opp is not None
    assert opp[0, :5].tolist() == [True, True, True, False, False]

    logits = torch.zeros(1, 32, len(keys), requires_grad=True)
    loss = vp._reward_loss(logits, chosen, rewards, opportunity=opp)
    assert float(loss.item()) > 0.0
    loss.backward()
    g = logits.grad[0]

    assert g[0, keys.index("mouse_right")].item() < 0.0
    for i, k in enumerate(keys):
        if k != "mouse_right":
            assert g[0, i].item() == 0.0

    assert g[1, keys.index("dodge")].item() < 0.0
    for i, k in enumerate(keys):
        if k != "dodge":
            assert g[1, i].item() == 0.0

    move_indices = [keys.index(k) for k in ("move_up", "move_down", "move_left", "move_right")]
    for i in move_indices:
        assert g[2, i].item() < 0.0
    for i, k in enumerate(keys):
        if i not in move_indices:
            assert g[2, i].item() == 0.0

    assert g[3, keys.index("dodge")].item() < 0.0
    assert g[4, keys.index("mouse_right")].item() > 0.0

    partial_keys = ["dodge", "mouse_right", "move_up", "move_left"]
    move_labels = vp._Labels()
    move_labels.extend([["idle_move"]])
    move_vals = torch.tensor([[-1.0, 0.0]], dtype=torch.float32)
    move_aux = vp._auxiliary([(torch.zeros(1, 1), move_labels, move_vals)], partial_keys)
    assert move_aux is not None
    _, m_chosen, m_rewards = move_aux
    m_opp = getattr(move_aux, "opportunity", None)

    already_moving = torch.tensor([[[-2.0, -2.0, 4.0, -3.0]] + [[0.0] * 4] * 31], requires_grad=True)
    vp._reward_loss(already_moving, m_chosen, m_rewards, opportunity=m_opp).backward()
    assert already_moving.grad[0, 0, 0].item() == 0.0
    assert already_moving.grad[0, 0, 1].item() == 0.0
    assert abs(already_moving.grad[0, 0, 3].item()) < 0.01

    leaning = torch.tensor([[[-2.0, -2.0, -0.5, -2.5]] + [[0.0] * 4] * 31], requires_grad=True)
    vp._reward_loss(leaning, m_chosen, m_rewards, opportunity=m_opp).backward()
    assert abs(leaning.grad[0, 0, 2].item()) > abs(leaning.grad[0, 0, 3].item())

    extreme = torch.tensor([[[-50.0, -50.0, -50.0, -50.0]] + [[0.0] * 4] * 31], requires_grad=True)
    ext_loss = vp._reward_loss(extreme, m_chosen, m_rewards, opportunity=m_opp)
    assert torch.isfinite(ext_loss)
    ext_loss.backward()
    assert torch.isfinite(extreme.grad).all()
    assert extreme.grad[0, 0, 2].item() < 0.0
    assert extreme.grad[0, 0, 3].item() < 0.0
    assert extreme.grad[0, 0, 0].item() == 0.0
    assert extreme.grad[0, 0, 1].item() == 0.0

    assert vp._auxiliary([(torch.zeros(1, 1), move_labels, move_vals)], ["dodge", "mouse_right"]) is None


def test_opportunity_batch_separation_and_no_leakage(tmp_path):
    root = tmp_path / "training"
    keys = ["dodge", "mouse_right", "move_up"]
    shared_opp = _jpg_bytes(999)

    def mixed_rows(include_shared=False):
        rows = [dict(actions=["dodge"], reward=1.0) for _ in range(6)]
        rows += [dict(actions=["mouse_right"], reward=-1.0) for _ in range(6)]
        rows += [dict(actions=["idle_attack"], cursor=None, reward=-1.0) for _ in range(2)]
        rows += [dict(actions=["idle_move"], cursor=None, reward=-0.5) for _ in range(2)]
        return rows

    b1, _ = _write_feedback_batch(root, "api_b1", mixed_rows(), mtime=201, seed=1,
                                  shared_bytes={12: shared_opp})
    b2, _ = _write_feedback_batch(root, "api_b2", mixed_rows(), mtime=202, seed=2)
    b3, _ = _write_feedback_batch(root, "api_b3",
                                  [dict(actions=["idle_attack"], cursor=None, reward=-1.0) for _ in range(4)],
                                  mtime=203, seed=3, shared_bytes={0: shared_opp})
    train_b, eval_b, eval_hashes, suff = vp._split_feedback_batches([b1, b2, b3], keys, None, set())
    assert suff is True
    assert set(eval_b) == {b1, b2}
    assert train_b == [b3]
    assert hashlib.sha256(shared_opp).hexdigest() in eval_hashes

    opp_only_root = tmp_path / "opp_only"
    o1, _ = _write_feedback_batch(opp_only_root, "api_o1",
                                  [dict(actions=["dodge"], reward=1.0) for _ in range(12)]
                                  + [dict(actions=["idle_evade"], cursor=None, reward=-1.0) for _ in range(12)],
                                  mtime=201, seed=10)
    o2, _ = _write_feedback_batch(opp_only_root, "api_o2",
                                  [dict(actions=["dodge"], reward=1.0) for _ in range(12)]
                                  + [dict(actions=["idle_evade"], cursor=None, reward=-1.0) for _ in range(12)],
                                  mtime=202, seed=11)
    o3, _ = _write_feedback_batch(opp_only_root, "api_o3",
                                  [dict(actions=["dodge"], reward=1.0) for _ in range(6)]
                                  + [dict(actions=["idle_evade"], cursor=None, reward=-1.0) for _ in range(6)],
                                  mtime=203, seed=12)
    tr_o, ev_o, _, suff_o = vp._split_feedback_batches([o1, o2, o3], keys, None, set())
    assert suff_o is False
    assert ev_o == []
    assert tr_o == [o1, o2, o3]


def test_evaluate_outcome_opportunity_prevents_key_spam_inflation():
    keys = ["dodge", "mouse_right", "move_up", "move_down", "move_left", "move_right"]

    class ConstHead(torch.nn.Module):
        def __init__(self, table):
            super().__init__()
            self.register_buffer("table", torch.tensor(table, dtype=torch.float32))

        def forward(self, features, state=None):
            return self.table[features[..., 0].long()], state

    rows = (
        [["dodge"]] * 10
        + [["mouse_right"]] * 10
        + [["idle_attack"]] * 4
        + [["idle_evade"]] * 4
        + [["idle_move"]] * 4
    )
    rewards = torch.tensor(
        [[1.0, 0.0]] * 10
        + [[-1.0, 0.0]] * 10
        + [[-1.0, 0.0]] * 12,
        dtype=torch.float32,
    )
    features = torch.arange(len(rows), dtype=torch.float32).unsqueeze(1)
    labels = vp._Labels()
    labels.extend(rows)
    data = [(features, labels, rewards)]

    all_on = ConstHead([[5.0] * len(keys) + [0.0, 0.0]] * len(rows))
    res_on = vp._evaluate_outcome(all_on, keys, data)
    assert res_on["ready"] is True
    assert res_on["score"] < 50.0
    assert res_on["opportunity_score"] < 10.0
    assert res_on["opportunity_samples"] == 12

    all_off = ConstHead([[-5.0] * len(keys) + [0.0, 0.0]] * len(rows))
    res_off = vp._evaluate_outcome(all_off, keys, data)
    assert res_off["ready"] is True
    assert res_off["score"] < 50.0
    assert res_off["opportunity_score"] < 10.0

    good_table = (
        [[3.0, -3.0, -3.0, -3.0, -3.0, -3.0, 0.0, 0.0]] * 10
        + [[-3.0, -3.0, -3.0, -3.0, -3.0, -3.0, 0.0, 0.0]] * 10
        + [[-3.0, 3.0, -3.0, -3.0, -3.0, -3.0, 0.0, 0.0]] * 4
        + [[3.0, -3.0, -3.0, -3.0, -3.0, -3.0, 0.0, 0.0]] * 4
        + [[-3.0, -3.0, 3.0, -3.0, -3.0, -3.0, 0.0, 0.0]] * 4
    )
    res_good = vp._evaluate_outcome(ConstHead(good_table), keys, data)
    assert res_good["ready"] is True
    assert res_good["score"] > 85.0
    assert res_good["opportunity_score"] > 85.0

    wasd_spam_table = (
        good_table[:28]
        + [[-3.0, -3.0, 5.0, 5.0, 5.0, 5.0, 0.0, 0.0]] * 4
    )
    res_wasd_spam = vp._evaluate_outcome(ConstHead(wasd_spam_table), keys, data)
    assert res_wasd_spam["opportunity_score"] < res_good["opportunity_score"] - 20.0

    no_reg_neg_labels = vp._Labels()
    no_reg_neg_labels.extend([["dodge"]] * 10 + [["idle_evade"]] * 10)
    no_reg_neg_rewards = torch.tensor([[1.0, 0.0]] * 10 + [[-1.0, 0.0]] * 10, dtype=torch.float32)
    res_no_neg = vp._evaluate_outcome(
        ConstHead([[5.0, -5.0, -5.0, -5.0, -5.0, -5.0, 0.0, 0.0]] * 20),
        keys,
        [(torch.arange(20, dtype=torch.float32).unsqueeze(1), no_reg_neg_labels, no_reg_neg_rewards)],
    )
    assert res_no_neg["ready"] is False
    assert res_no_neg["score"] is None


def test_economy_weights_validation_rejects_malformed_symlink_hardlink_huge(tmp_path, monkeypatch):
    assert vp._economy_weights(tmp_path) == {}
    path = tmp_path / "vision_economy_weights.json"
    d1, d2, d3, d4 = ("a" * 64, "b" * 64, "c" * 64, "d" * 64)

    valid = dict(
        version=1,
        points_per_exalted=1000,
        points_by_digest={d1: 1000, d2: -1000, d3: 3000, d4: -3000},
        total_points=0,
    )
    path.write_text(json.dumps(valid), encoding="utf8")
    assert vp._economy_weights(tmp_path) == {d1: 1000, d2: -1000, d3: 3000, d4: -3000}

    bad_payloads = [
        dict(valid, total_points=1000),
        dict(valid, version=2),
        dict(valid, version=True),
        dict(valid, points_per_exalted=500),
        dict(valid, points_per_exalted=1000.0),
        dict(valid, extra=1),
        dict(version=1, points_per_exalted=1000, points_by_digest={d1: 0}, total_points=0),
        dict(version=1, points_per_exalted=1000, points_by_digest={d1: 1500}, total_points=1500),
        dict(version=1, points_per_exalted=1000, points_by_digest={d1: 1000.0}, total_points=1000),
        dict(version=1, points_per_exalted=1000, points_by_digest={d1: True}, total_points=1),
        dict(version=1, points_per_exalted=1000, points_by_digest={"A" * 64: 1000}, total_points=1000),
        dict(version=1, points_per_exalted=1000, points_by_digest={"short": 1000}, total_points=1000),
        dict(version=1, points_per_exalted=1000, points_by_digest={d1: 10**9}, total_points=10**9),
        dict(version=1, points_per_exalted=1000, points_by_digest={d1: -10**9}, total_points=-10**9),
    ]
    for payload in bad_payloads:
        path.write_text(json.dumps(payload), encoding="utf8")
        assert vp._economy_weights(tmp_path) == {}

    path.write_text(
        '{"version":1,"points_per_exalted":1000,"points_by_digest":{"' + d1 + '":1000,"' + d1 + '":1000},"total_points":2000}',
        encoding="utf8",
    )
    assert vp._economy_weights(tmp_path) == {}

    path.write_text(json.dumps(valid), encoding="utf8")
    alias = tmp_path / "hardlink_alias.json"
    os.link(path, alias)
    assert vp._economy_weights(tmp_path) == {}
    alias.unlink()
    assert vp._economy_weights(tmp_path) == {d1: 1000, d2: -1000, d3: 3000, d4: -3000}

    monkeypatch.setattr(vp, "_is_reparse_or_link", lambda p: True)
    assert vp._economy_weights(tmp_path) == {}


def test_economy_weight_bounded_monotone_dominates_regular():
    assert vp._economy_weight(0) == 0.0
    w1 = vp._economy_weight(1000)
    w3 = vp._economy_weight(3000)
    w10 = vp._economy_weight(10000)
    w100 = vp._economy_weight(100000)
    assert 6.0 < w1 < w3 < w10 < w100 <= 32.0
    assert vp._economy_weight(-1000) == pytest.approx(w1)
    assert vp._economy_weight(-3000) == pytest.approx(w3)


def test_economy_fit_gradients_single_key_signed_magnitudes_and_safety(monkeypatch):
    class Probe(torch.nn.Module):
        def __init__(self, n_keys):
            super().__init__()
            self.output = torch.nn.Parameter(torch.zeros(1, 32, n_keys + 2))

        def forward(self, features, state=None):
            return self.output, state

    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self: None)

    def run_probe(keys, action_rows, econ_rows, digests=None):
        labels = vp._Labels()
        labels.extend(action_rows)
        if econ_rows is not None:
            labels.economy.extend(econ_rows)
        if digests is not None:
            labels.digests.extend(digests)
        n = len(action_rows)
        coords = torch.full((n, 2), 0.75, dtype=torch.float32)
        model = Probe(len(keys))
        vp._fit([(torch.zeros(n, 1), labels, coords)], keys, model)
        return model.output.grad[0].detach().clone()

    g_reg = run_probe(["dodge"], [["dodge"]], [0])
    g_p1 = run_probe(["dodge"], [["dodge"]], [1000])
    g_p3 = run_probe(["dodge"], [["dodge"]], [3000])
    g_n1 = run_probe(["dodge"], [["dodge"]], [-1000])
    g_n3 = run_probe(["dodge"], [["dodge"]], [-3000])

    assert g_p1[0, 0].item() < g_reg[0, 0].item() < 0.0
    assert g_p3[0, 0].item() < g_p1[0, 0].item()
    assert abs(g_p1[0, 0].item()) > 6.0 * abs(g_reg[0, 0].item())

    assert g_n1[0, 0].item() > 0.0
    assert g_n3[0, 0].item() > g_n1[0, 0].item()
    assert g_n1[0, 1:].abs().sum().item() == 0.0
    assert g_n3[0, 1:].abs().sum().item() == 0.0

    g_neg_multi = run_probe(["dodge", "mouse_right"], [["dodge"]], [-3000])
    assert g_neg_multi[0, 0].item() > 0.0
    assert g_neg_multi[0, 1].item() == 0.0
    assert g_neg_multi[0, 2].item() == 0.0
    assert g_neg_multi[0, 3].item() == 0.0

    g_empty_base = run_probe(["dodge"], [[]], [0])
    g_empty_pos = run_probe(["dodge"], [[]], [3000])
    g_empty_neg = run_probe(["dodge"], [[]], [-3000])
    torch.testing.assert_close(g_empty_pos, g_empty_base)
    torch.testing.assert_close(g_empty_neg, g_empty_base)

    g_missing_proof = run_probe(["dodge"], [["dodge"]], None)
    torch.testing.assert_close(g_missing_proof, g_reg)

    dup_digest = "e" * 64
    g_dup = run_probe(
        ["dodge"],
        [["dodge"], ["dodge"]],
        [3000, 3000],
        digests=[dup_digest, dup_digest],
    )
    assert g_dup[0, 0].item() < g_dup[1, 0].item() < 0.0
    assert abs(g_dup[0, 0].item()) > 6.0 * abs(g_dup[1, 0].item())


def test_train_economy_trusted_teacher_only_no_val_leak_and_no_repeat_across_fits(tmp_path, monkeypatch):
    root = tmp_path / "training"
    out = tmp_path / "stage"
    shared_dup = _jpg_bytes(505)

    fit_rows = [
        dict(actions=["dodge"], cursor=[0.2, 0.3]),
        dict(actions=["mouse_right"], cursor=[0.4, 0.5]),
        dict(actions=["dodge"], cursor=[0.6, 0.7]),
        dict(actions=[], cursor=[0.5, 0.5]),
    ]
    s_fit, fit_digests = _write_human_session(
        root, "s_fit", fit_rows, mtime=101, seed=1, shared_bytes={0: shared_dup, 2: shared_dup}
    )
    s_val, val_digests = _write_human_session(root, "s_val", fit_rows[:2], mtime=102, seed=2)
    unseen_digest = "f" * 64

    econ_file = root / "vision_economy_weights.json"
    econ_payload = dict(
        version=1,
        points_per_exalted=1000,
        points_by_digest={
            fit_digests[0]: 3000,
            fit_digests[1]: -1000,
            fit_digests[3]: 1000,
            val_digests[0]: 3000,
            unseen_digest: -3000,
        },
        total_points=3000,
    )
    econ_file.write_text(json.dumps(econ_payload), encoding="utf8")

    (root / "vision_teacher_weights.json").write_text(
        json.dumps({fit_digests[0]: 2.0}), encoding="utf8"
    )

    encoder = torch.nn.Linear(1, 1)
    monkeypatch.setattr(vp, "_prior", lambda r: (None, None))
    monkeypatch.setattr(vp, "_device", lambda d: torch.device("cpu"))
    monkeypatch.setattr(vp, "_encoder", lambda pretrained: encoder)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(vp, "_features", lambda net, frames, device: torch.zeros(len(frames), vp.DIM))
    monkeypatch.setattr(vp, "_motion", lambda frame, prev: (torch.zeros(vp._FLOW), prev))
    monkeypatch.setattr(vp, "_exam_split", lambda r, p: (
        dict(evaluate=lambda *a, **kw: dict(score=80.0, regressed=False, previous_score=None)),
        [s_fit], [s_val], set(),
    ))
    monkeypatch.setattr(vp.runpy, "run_path", lambda path, **kw: dict(
        prepare=lambda r: set(),
        evaluate=lambda *a, **kw: dict(ready=False, exam_id=None, score=None),
    ))

    extract_econ_calls = []
    orig_extract = vp._extract

    def spy_extract(folders, *args, **kwargs):
        extract_econ_calls.append((tuple(p.name for p in folders), bool(kwargs.get("economy_weights"))))
        return orig_extract(folders, *args, **kwargs)

    monkeypatch.setattr(vp, "_extract", spy_extract)

    m_untrusted = vp.train(root, out, "cpu", teacher=False)
    assert m_untrusted["economy"]["applied_events"] == 0
    assert m_untrusted["economy"]["net_points"] == 0
    assert all(not used for _, used in extract_econ_calls)

    extract_econ_calls.clear()
    m_trusted = vp.train(root, out, "cpu", teacher=True)
    econ = m_trusted["economy"]
    assert econ["points_per_exalted"] == 1000
    assert econ["applied_events"] == 2
    assert econ["positive_events"] == 1
    assert econ["negative_events"] == 1
    assert econ["net_points"] == 2000
    assert econ["gross_positive_points"] == 3000
    assert econ["gross_negative_points"] == -1000
    assert econ["max_abs_points"] == 3000
    assert econ["net_exalted"] == pytest.approx(2.0)
    assert econ["duplicate_skipped"] >= 1
    assert econ["rejected_unseen"] >= 2
    assert set(econ["scored_digests"]) == {fit_digests[0], fit_digests[1]}
    assert (("s_val",), False) in extract_econ_calls

    s_fit2, _ = _write_human_session(
        root, "s_fit2", [dict(actions=["dodge"], cursor=[0.2, 0.3])],
        mtime=103, seed=3, shared_bytes={0: shared_dup},
    )
    prior_policy = vp.VisionPolicy(out / "candidate.pt", "cpu")
    prior_policy.net = encoder
    monkeypatch.setattr(vp, "_prior", lambda r: (prior_policy, m_trusted))
    monkeypatch.setattr(vp, "_exam_split", lambda r, p: (
        dict(evaluate=lambda *a, **kw: dict(score=80.0, regressed=False, previous_score=80.0)),
        [s_fit, s_fit2], [s_val], set(),
    ))
    m_second = vp.train(root, out, "cpu", teacher=True)
    assert m_second["economy"]["applied_events"] == 0
    assert m_second["economy"]["net_points"] == 0
    assert m_second["economy"]["rejected_stale"] >= 2


def test_train_with_opportunity_feedback_never_adds_sentinel_to_keys(tmp_path, monkeypatch):
    root = tmp_path / "training"
    out = tmp_path / "stage"
    human_rows = [
        dict(actions=["mouse_right"], cursor=[0.2, 0.3]),
        dict(actions=["dodge"], cursor=[0.5, 0.5]),
        dict(actions=["move_up", "mouse_right"], cursor=[0.8, 0.7]),
    ] * 2
    s_fit, _ = _write_human_session(root, "s_fit", human_rows, mtime=101, seed=1)
    s_val, _ = _write_human_session(root, "s_val", human_rows, mtime=102, seed=2)

    for idx in range(1, 5):
        fb_rows = (
            [dict(actions=["dodge"], reward=1.0) for _ in range(6)]
            + [dict(actions=["mouse_right"], reward=-1.0) for _ in range(6)]
            + [dict(actions=["idle_attack"], cursor=None, reward=-1.0) for _ in range(2)]
            + [dict(actions=["idle_evade"], cursor=None, reward=-0.5) for _ in range(2)]
            + [dict(actions=["idle_move"], cursor=None, reward=-0.5) for _ in range(2)]
        )
        _write_feedback_batch(root, f"api_b{idx}", fb_rows, mtime=200 + idx, seed=10 + idx)

    encoder = torch.nn.Linear(1, 1)
    monkeypatch.setattr(vp, "_prior", lambda r: (None, None))
    monkeypatch.setattr(vp, "_device", lambda d: torch.device("cpu"))
    monkeypatch.setattr(vp, "_encoder", lambda pretrained: encoder)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(vp, "_features", lambda net, frames, device: torch.zeros(len(frames), vp.DIM))
    monkeypatch.setattr(vp, "_motion", lambda frame, prev: (torch.zeros(vp._FLOW), prev))
    monkeypatch.setattr(vp, "_exam_split", lambda r, p: (
        dict(evaluate=lambda *a, **kw: dict(score=80.0, regressed=False, previous_score=None)),
        [s_fit], [s_val], set(),
    ))
    monkeypatch.setattr(vp.runpy, "run_path", lambda path, **kw: dict(
        prepare=lambda r: set(),
        evaluate=lambda *a, **kw: dict(ready=False, exam_id=None, score=None),
    ))

    metrics = vp.train(root, out, "cpu")
    saved = torch.load(out / "candidate.pt", map_location="cpu", weights_only=True)
    for sentinel in ("idle_attack", "idle_evade", "idle_move"):
        assert sentinel not in saved["keys"]
    assert metrics["outcome_validation"]["ready"] is True
    assert metrics["outcome_validation"]["opportunity_samples"] >= 12
    assert metrics["outcome_validation"]["opportunity_score"] is not None
