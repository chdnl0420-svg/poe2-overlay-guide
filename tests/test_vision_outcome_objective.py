import hashlib
import json
import os

import cv2
import numpy as np
import pytest
import torch

from play_runtime import vision_bridge as vb
from play_runtime import vision_policy as vp


def _write_human_session(root, name, rows, mtime=100, seed=1):
    folder = root / "sessions" / name
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    lines = []
    for i, row in enumerate(rows):
        rel = f"frames/h_{i:04d}.jpg"
        img = np.zeros((576, 960, 3), dtype=np.uint8)
        img[10:20, 10:20] = [(seed * 19 + i) % 256, (mtime + i * 5) % 256, (len(name) * 17 + i) % 256]
        (folder / rel).write_bytes(cv2.imencode(".jpg", img)[1].tobytes())
        item = dict(t=float(i) * 0.1, frame=rel, actions=list(row["actions"]), segment=1)
        if "cursor" in row:
            item["cursor"] = row["cursor"]
        lines.append(json.dumps(item))
    manifest = folder / "manifest.jsonl"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf8")
    os.utime(manifest, (mtime, mtime))
    return folder


def _write_feedback_batch(root, name, rows, mtime=200, *, seed=1, shared_bytes=None):
    folder = root / "vision_feedback" / name
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    lines = []
    for i, row in enumerate(rows):
        rel = f"frames/fb_{i:04d}.jpg"
        if shared_bytes is not None and i in shared_bytes:
            raw = shared_bytes[i]
        else:
            img = np.zeros((576, 960, 3), dtype=np.uint8)
            img[30:40, 30:40] = [(seed * 31 + i) % 256, (mtime + i * 11) % 256, (len(name) * 23 + i * 3) % 256]
            raw = cv2.imencode(".jpg", img)[1].tobytes()
        (folder / rel).write_bytes(raw)
        item = dict(
            t=float(i) * 0.1,
            frame=rel,
            actions=list(row["actions"]),
            reward=row["reward"],
            segment=row.get("segment", 1),
        )
        lines.append(json.dumps(item))
    manifest = folder / "manifest.jsonl"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf8")
    os.utime(manifest, (mtime, mtime))
    return folder


def _balanced_fb_rows(n_pos=6, n_neg=6, *, pos_action="dodge", neg_action="mouse_right"):
    rows = []
    for i in range(n_pos):
        rows.append(dict(actions=[pos_action], reward=1.0 if i % 2 == 0 else 2 / 3))
    for i in range(n_neg):
        rows.append(dict(actions=[neg_action], reward=-1.0 if i % 2 == 0 else -2 / 3))
    return rows


def _human_rows(count=6):
    rows = []
    for i in range(count):
        if i % 3 == 0:
            rows.append(dict(actions=["mouse_right"], cursor=[0.2, 0.3]))
        elif i % 3 == 1:
            rows.append(dict(actions=["dodge"], cursor=[0.5, 0.5]))
        else:
            rows.append(dict(actions=["move_up", "mouse_right"], cursor=[0.8, 0.7]))
    return rows


def test_split_feedback_batches_deterministic_whole_unseen_and_no_overlap(tmp_path):
    root = tmp_path / "training"
    keys = ["dodge", "mouse_right", "move_up"]
    b1 = _write_feedback_batch(root, "api_b1", _balanced_fb_rows(6, 6), mtime=201, seed=1)
    b2 = _write_feedback_batch(root, "api_b2", _balanced_fb_rows(6, 6), mtime=202, seed=2)
    b3 = _write_feedback_batch(root, "api_b3", _balanced_fb_rows(6, 6), mtime=203, seed=3)
    b4 = _write_feedback_batch(root, "api_b4", _balanced_fb_rows(6, 6), mtime=204, seed=4)
    folders = [b1, b2, b3, b4]

    split1 = vp._split_feedback_batches(folders, keys, None, set())
    split2 = vp._split_feedback_batches(folders, keys, None, set())
    assert split1 == split2
    train_b, eval_b, eval_hashes, sufficient = split1
    assert sufficient is True
    assert len(eval_b) >= vp._OUTCOME_MIN_EVAL_BATCHES
    assert len(train_b) >= 1
    assert set(train_b).isdisjoint(eval_b)
    assert set(train_b) | set(eval_b) == set(folders)
    assert len(eval_hashes) >= vp._OUTCOME_MIN_POS + vp._OUTCOME_MIN_NEG

    prior = dict(
        feedback_train_sessions=["api_b1", "api_b2"],
        feedback_eval_sessions=[],
    )
    train_p, eval_p, _, suff_p = vp._split_feedback_batches(folders, keys, prior, set())
    assert suff_p is True
    assert {p.name for p in eval_p} == {"api_b3", "api_b4"}
    assert {p.name for p in train_p} == {"api_b1", "api_b2"}

    legacy_prior = dict(feedback_frames=12, feedback_count=12)
    train_l, eval_l, eval_h_l, suff_l = vp._split_feedback_batches(folders, keys, legacy_prior, set())
    assert suff_l is False
    assert eval_l == []
    assert eval_h_l == set()
    assert train_l == folders

    bad_prior = dict(
        feedback_train_sessions=["api_b1"],
        feedback_eval_sessions=["API_B1"],
    )
    with pytest.raises(ValueError, match="feedback split"):
        vp._split_feedback_batches(folders, keys, bad_prior, set())


def test_split_feedback_batches_rejects_insufficient_or_overlapping_samples(tmp_path):
    root = tmp_path / "training"
    keys = ["dodge", "mouse_right"]

    only_one = [_write_feedback_batch(root, "api_one", _balanced_fb_rows(12, 12), mtime=201, seed=1)]
    tr, ev, _, suff = vp._split_feedback_batches(only_one, keys, None, set())
    assert suff is False and ev == [] and tr == only_one

    root_pos = tmp_path / "pos_only"
    p1 = _write_feedback_batch(root_pos, "api_p1", _balanced_fb_rows(12, 0), mtime=201, seed=1)
    p2 = _write_feedback_batch(root_pos, "api_p2", _balanced_fb_rows(12, 0), mtime=202, seed=2)
    p3 = _write_feedback_batch(root_pos, "api_p3", _balanced_fb_rows(12, 0), mtime=203, seed=3)
    tr, ev, _, suff = vp._split_feedback_batches([p1, p2, p3], keys, None, set())
    assert suff is False and ev == []

    root_dup = tmp_path / "dup"
    shared_img = cv2.imencode(".jpg", np.full((576, 960, 3), 42, dtype=np.uint8))[1].tobytes()
    shared = {i: shared_img for i in range(12)}
    d1 = _write_feedback_batch(root_dup, "api_d1", _balanced_fb_rows(6, 6), mtime=201, shared_bytes=shared)
    d2 = _write_feedback_batch(root_dup, "api_d2", _balanced_fb_rows(6, 6), mtime=202, shared_bytes=shared)
    d3 = _write_feedback_batch(root_dup, "api_d3", _balanced_fb_rows(6, 6), mtime=203, shared_bytes=shared)
    tr, ev, _, suff = vp._split_feedback_batches([d1, d2, d3], keys, None, set())
    assert suff is False and ev == []

    root_split_sign = tmp_path / "split_sign"
    s1 = _write_feedback_batch(root_split_sign, "api_s1", _balanced_fb_rows(12, 0), mtime=201, seed=1)
    s2 = _write_feedback_batch(root_split_sign, "api_s2", _balanced_fb_rows(0, 12), mtime=202, seed=2)
    s3 = _write_feedback_batch(root_split_sign, "api_s3", _balanced_fb_rows(8, 8), mtime=203, seed=3)
    tr, ev, _, suff = vp._split_feedback_batches([s1, s2, s3], keys, None, set())
    assert suff is True
    assert len(ev) == 2 and len(tr) == 1
    assert set(ev) == {s1, s2} and tr == [s3]


def test_evaluate_outcome_sign_balanced_chosen_action_reward_prediction():
    keys = ["dodge", "mouse_right", "move_up"]

    class ConstHead(torch.nn.Module):
        def __init__(self, logits_per_frame):
            super().__init__()
            self.register_buffer("table", torch.tensor(logits_per_frame, dtype=torch.float32))

        def forward(self, features, state=None):
            idx = features[..., 0].long()
            return self.table[idx], state

    n_pos, n_neg = 20, 10
    features = torch.arange(n_pos + n_neg, dtype=torch.float32).unsqueeze(1)
    labels = vp._Labels()
    labels.extend([["dodge"]] * n_pos + [["mouse_right"]] * n_neg)
    rewards = torch.tensor([[1.0, 0.0]] * n_pos + [[-1.0, 0.0]] * n_neg, dtype=torch.float32)
    data = [(features, labels, rewards)]

    all_on = ConstHead([[5.0, 5.0, 5.0, 0.0, 0.0]] * (n_pos + n_neg))
    res_on = vp._evaluate_outcome(all_on, keys, data)
    assert res_on["ready"] is True
    assert res_on["score"] == pytest.approx(50.0, abs=0.5)

    all_off = ConstHead([[-5.0, -5.0, -5.0, 0.0, 0.0]] * (n_pos + n_neg))
    res_off = vp._evaluate_outcome(all_off, keys, data)
    assert res_off["ready"] is True
    assert res_off["score"] == pytest.approx(50.0, abs=0.5)

    good_rows = [[3.0, -3.0, 9.0, 0.0, 0.0]] * n_pos + [[9.0, -3.0, 9.0, 0.0, 0.0]] * n_neg
    good_head = ConstHead(good_rows)
    res_good = vp._evaluate_outcome(good_head, keys, data)
    assert res_good["score"] > 90.0
    assert res_good["positive_score"] > 90.0
    assert res_good["negative_score"] > 90.0
    assert res_good["balanced_accuracy"] == pytest.approx(100.0)
    assert res_good["positive_samples"] == n_pos
    assert res_good["negative_samples"] == n_neg

    bad_rows = [[-3.0, 3.0, 0.0, 0.0, 0.0]] * n_pos + [[0.0, 3.0, 0.0, 0.0, 0.0]] * n_neg
    res_bad = vp._evaluate_outcome(ConstHead(bad_rows), keys, data)
    assert res_bad["score"] < 10.0

    only_pos_data = [(features[:n_pos], labels[:n_pos], rewards[:n_pos])]
    res_one_sided = vp._evaluate_outcome(good_head, keys, only_pos_data)
    assert res_one_sided["ready"] is False
    assert res_one_sided["score"] is None
    assert res_one_sided["positive_score"] is None
    assert res_one_sided["negative_score"] is None

    subset_head = ConstHead([[3.0, 0.0, 0.0]] * (n_pos + n_neg))
    res_subset = vp._evaluate_outcome(subset_head, ["dodge"], data)
    assert res_subset["ready"] is True
    assert res_subset["positive_score"] > 90.0
    assert res_subset["negative_score"] == pytest.approx(100.0)


def test_feedback_weight_increases_gradually_with_evidence_and_preserves_fallback():
    assert vp._feedback_weight(torch.zeros(1, 32), 500, outcome_reliable=False) == 0.0
    assert vp._feedback_weight(torch.zeros(1, 32), 500, outcome_reliable=True) == 0.0

    small = torch.tensor([[1.0] * 5 + [-1.0] * 5 + [0.0] * 22])
    assert vp._feedback_weight(small, 500, outcome_reliable=False) == pytest.approx(10 / 500)

    one_sided = torch.tensor([[1.0] * 32] * 4)
    w_one = vp._feedback_weight(one_sided, 500, outcome_reliable=True)
    assert w_one <= 0.1

    weights = []
    for per_sign in (10, 20, 40, 80, 200):
        seq = torch.tensor([1.0] * per_sign + [-1.0] * per_sign)
        weights.append(vp._feedback_weight(seq, 2000, outcome_reliable=True))
    assert weights == sorted(weights)
    assert len(set(weights)) == len(weights)
    assert weights[0] > 0.1
    assert weights[-1] <= 0.6


def test_fit_uses_outcome_validation_for_best_epoch_independent_of_human_timing(monkeypatch):
    keys = ["dodge", "mouse_right"]

    class DummyHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.step_val = torch.nn.Parameter(torch.zeros(1))

        def forward(self, features, state=None):
            out = torch.zeros(*features.shape[:-1], len(keys) + 2, device=features.device)
            return out + self.step_val, state

    train_labels = vp._Labels()
    train_labels.extend([["mouse_right"], ["dodge"]])
    train_data = [(torch.zeros(2, 1), train_labels, torch.full((2, 2), 0.5))]
    tune_labels = vp._Labels()
    tune_labels.extend([["mouse_right"], ["dodge"]])
    tune_data = [(torch.zeros(2, 1), tune_labels, torch.full((2, 2), 0.5))]
    outcome_labels = vp._Labels()
    outcome_labels.extend([["dodge"], ["mouse_right"]])
    outcome_data = [(torch.zeros(2, 1), outcome_labels, torch.tensor([[1.0, 0.0], [-1.0, 0.0]]))]

    counter = dict(n=0)

    def fake_step(self):
        counter["n"] += 1
        with torch.no_grad():
            for g in self.param_groups:
                for p in g["params"]:
                    p.fill_(float(counter["n"]))

    monkeypatch.setattr(torch.optim.AdamW, "step", fake_step)

    def fake_eval_human(m, eval_keys, data, baseline):
        e = int(round(float(m.step_val.item())))
        s = 0.95 if e == 12 else 0.55
        return dict(
            active_accuracy=s, baseline=0.1, attack_precision=s, attack_recall=s,
            dodge_recall=s, cursor_error=1.0 - s, center_error=0.5,
            active_frames=10, mouse_frames=10, predicted_active=10, predicted_attacks=5,
            attacks=5, dodges=5, promoted=False, approved=False,
            dodge_events=dict(expected=1, predicted=1, matched=1, misses=0,
                              false_positives=0, precision=1.0, recall=1.0, f1=1.0,
                              insufficient=True),
        )

    def fake_eval_outcome(m, eval_keys, data):
        e = int(round(float(m.step_val.item())))
        raw = 0.88 if e == 5 else 0.52
        return dict(
            ready=True, score=round(raw * 100, 2), raw=raw,
            positive_score=round(raw * 100, 2), negative_score=round(raw * 100, 2),
            balanced_accuracy=round(raw * 100, 2), positive_samples=12, negative_samples=12,
            total_samples=24,
        )

    monkeypatch.setattr(vp, "_evaluate", fake_eval_human)
    monkeypatch.setattr(vp, "_evaluate_outcome", fake_eval_outcome)

    model_out = DummyHead()
    sel_out = {}
    vp._fit(train_data, keys, model_out, tuning=tune_data, outcome_eval=outcome_data, selection=sel_out)
    assert sel_out["best_epoch"] == 5
    assert sel_out["best_epoch_score"] == pytest.approx(88.0)
    assert sel_out["criterion"] == "reward_prediction_validation"
    assert sel_out["tuning_fallback"] is False
    assert float(model_out.step_val.item()) == pytest.approx(5.0)

    counter["n"] = 0
    model_human = DummyHead()
    sel_human = {}
    vp._fit(train_data, keys, model_human, tuning=tune_data, outcome_eval=None, selection=sel_human)
    assert sel_human["best_epoch"] == 12
    assert sel_human["criterion"] == "human_tuning"
    assert float(model_human.step_val.item()) == pytest.approx(12.0)


def _setup_outcome_train_env(tmp_path, monkeypatch, *, sufficient_fb=True,
                             outcome_prior=0.60, outcome_cand=0.86, outcome_best_epoch=4,
                             human_prior=0.80, human_cand=0.65,
                             exam_v1_prior=80.0, exam_v1_cand=72.0,
                             exam_v2_prior=80.0, exam_v2_cand=72.0,
                             cand_promoted=False, prior_promoted=False):
    root = tmp_path / "training"
    out = tmp_path / "stage"
    prior_dir = tmp_path / "vision-policy"
    prior_dir.mkdir(parents=True, exist_ok=True)

    s_seen = _write_human_session(root, "s_seen", _human_rows(6), mtime=100, seed=1)
    s_fit = _write_human_session(root, "s_fit", _human_rows(6), mtime=101, seed=2)
    s_tune = _write_human_session(root, "s_tune", _human_rows(6), mtime=102, seed=3)
    s_held = _write_human_session(root, "s_held", _human_rows(6), mtime=103, seed=4)
    training = [s_seen, s_fit, s_tune]
    heldout = [s_held]

    if sufficient_fb:
        _write_feedback_batch(root, "api_b1", _balanced_fb_rows(8, 8), mtime=201, seed=11)
        _write_feedback_batch(root, "api_b2", _balanced_fb_rows(8, 8), mtime=202, seed=12)
        _write_feedback_batch(root, "api_b3", _balanced_fb_rows(8, 8), mtime=203, seed=13)
        _write_feedback_batch(root, "api_b4", _balanced_fb_rows(8, 8), mtime=204, seed=14)
    else:
        _write_feedback_batch(root, "api_tiny", _balanced_fb_rows(3, 0), mtime=201, seed=11)

    keys = ["dodge", "mouse_right", "move_up"]
    prior_head = vp._MotionHead(keys).eval()
    with torch.no_grad():
        prior_head.out.bias.fill_(0.0)
    prior_ckpt = prior_dir / "candidate.pt"
    prior_encoder = torch.nn.Linear(1, 1)
    torch.save(dict(keys=keys, encoder=prior_encoder.state_dict(),
                    head=prior_head.state_dict()), prior_ckpt)
    prior_bytes = prior_ckpt.read_bytes()
    prior_report = dict(
        train_sessions=["s_seen"],
        validation_sessions=["s_held"],
        validation_frames=120,
        active_frames=120,
        mouse_frames=40,
        attacks=40,
        dodges=20,
        active_accuracy=0.92 if prior_promoted else human_prior,
        baseline=0.1,
        attack_precision=0.92 if prior_promoted else human_prior,
        attack_recall=0.92 if prior_promoted else human_prior,
        dodge_recall=0.85 if prior_promoted else human_prior,
        cursor_error=0.05 if prior_promoted else 0.2,
        center_error=0.5,
        promoted=prior_promoted,
        feedback_frames=0,
        feedback_count=0,
        sha256=hashlib.sha256(prior_bytes).hexdigest(),
        exam=dict(score=exam_v1_prior, exam_id="ex1"),
        exam_v2=dict(ready=True, exam_id="ex2", score=exam_v2_prior),
    )
    (prior_dir / "metrics.json").write_text(json.dumps(prior_report), encoding="utf8")

    class FakePrior:
        def __init__(self):
            self.net = prior_encoder
            self.head = prior_head
            self.keys = keys

    timeline = []
    monkeypatch.setattr(vp, "_prior", lambda r: (FakePrior(), prior_report))
    monkeypatch.setattr(vp, "_device", lambda d: torch.device("cpu"))
    monkeypatch.setattr(vp, "_encoder", lambda pretrained: prior_encoder)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(vp, "_features", lambda net, frames, device: torch.zeros(len(frames), vp.DIM))
    monkeypatch.setattr(vp, "_motion", lambda frame, prev: (torch.zeros(vp._FLOW), prev))

    def fake_exam_eval(r, report, candidate, previous, eval_keys, net, policy_ns):
        timeline.append(("exam_v1", float(candidate.out.bias[0].item())))
        return dict(
            score=exam_v1_cand, action=exam_v1_cand, attack=exam_v1_cand,
            dodge=exam_v1_cand, aim=exam_v1_cand, previous_score=exam_v1_prior,
            regressed=exam_v1_cand < exam_v1_prior, exam_id="ex1", frames=6,
        )

    def fake_exam_v2_eval(r, candidate, eval_keys, net, policy_ns):
        timeline.append(("exam_v2", float(candidate.out.bias[0].item())))
        return dict(ready=True, exam_id="ex2", score=exam_v2_cand, expected=20, required=20)

    monkeypatch.setattr(vp, "_exam_split", lambda r, p: (
        dict(evaluate=fake_exam_eval), training, heldout, set()
    ))
    monkeypatch.setattr(vp.runpy, "run_path", lambda path, **kw: dict(
        prepare=lambda r: set(), evaluate=fake_exam_v2_eval,
    ))

    epoch_box = dict(n=0)

    def fake_step(self):
        epoch_box["n"] += 1
        with torch.no_grad():
            bias = [p for g in self.param_groups for p in g["params"] if p.ndim == 1][-1]
            bias.fill_(float(epoch_box["n"]))

    monkeypatch.setattr(torch.optim.AdamW, "step", fake_step)

    def fake_eval_human(m, eval_keys, data, baseline, *, predictions=None):
        is_prior = m is prior_head
        val = human_prior if is_prior else (0.92 if cand_promoted else human_cand)
        return dict(
            active_accuracy=val, baseline=0.1, attack_precision=val, attack_recall=val,
            dodge_recall=val, cursor_error=0.05 if (not is_prior and cand_promoted) else (1.0 - val),
            center_error=0.5, active_frames=120 if cand_promoted else 6,
            mouse_frames=40 if cand_promoted else 4, predicted_active=6, predicted_attacks=4,
            attacks=40 if cand_promoted else 4, dodges=20 if cand_promoted else 2,
            promoted=bool(cand_promoted and not is_prior), approved=False,
            dodge_events=dict(expected=2, predicted=2, matched=2, misses=0,
                              false_positives=0, precision=1.0, recall=1.0, f1=1.0,
                              insufficient=True),
        )

    def fake_eval_outcome(m, eval_keys, data):
        is_prior = m is prior_head
        tag = "prior" if is_prior else int(round(float(m.out.bias[0].item())))
        timeline.append(("outcome_eval", tag))
        if is_prior:
            raw = outcome_prior
        elif tag == outcome_best_epoch:
            raw = outcome_cand
        else:
            raw = 0.51
        pos = sum(1 for _, _, vals in data for v in vals if float(v[0].item()) > 0)
        neg = sum(1 for _, _, vals in data for v in vals if float(v[0].item()) < 0)
        return dict(
            ready=True, score=round(raw * 100, 2), raw=raw,
            positive_score=round(raw * 100, 2), negative_score=round(raw * 100, 2),
            balanced_accuracy=round(raw * 100, 2),
            positive_samples=pos, negative_samples=neg, total_samples=pos + neg,
        )

    monkeypatch.setattr(vp, "_evaluate", fake_eval_human)
    monkeypatch.setattr(vp, "_evaluate_outcome", fake_eval_outcome)
    return root, out, prior_dir, prior_bytes, timeline


def test_train_outcome_primary_non_regression_not_vetoed_by_human_timing_alone(tmp_path, monkeypatch):
    root, out, prior_dir, prior_bytes, timeline = _setup_outcome_train_env(
        tmp_path, monkeypatch, sufficient_fb=True,
        outcome_prior=0.60, outcome_cand=0.86, outcome_best_epoch=4,
        human_prior=0.80, human_cand=0.65,
        exam_v1_prior=80.0, exam_v1_cand=72.0,
        exam_v2_prior=80.0, exam_v2_cand=72.0,
        cand_promoted=False, prior_promoted=True,
    )
    events = []
    metrics = vp.train(root, out, "cpu", progress=lambda p, d: events.append((p, d)))

    assert metrics["validation_mode"] == "reward_prediction"
    assert metrics["best_epoch"] == 4
    assert metrics["best_epoch_score"] == pytest.approx(86.0)
    ov = metrics["outcome_validation"]
    assert ov["ready"] is True
    assert ov["is_actual_game_success"] is False
    assert ov["metric"] == "sign_balanced_chosen_action_reward_prediction"
    assert ov["score"] == pytest.approx(86.0)
    assert ov["previous_score"] == pytest.approx(60.0)
    assert ov["regressed"] is False
    assert len(ov["batches"]) >= vp._OUTCOME_MIN_EVAL_BATCHES
    assert set(metrics["feedback_train_sessions"]).isdisjoint(metrics["feedback_eval_sessions"])
    assert metrics["feedback_weight"] > 0.1

    assert metrics["regressed"] is False
    assert metrics["regression_reasons"] == []
    assert metrics["human_regressed"] is True
    assert any(r["gate"] == "exam" for r in metrics["diagnostic_regression_reasons"])
    assert any(r["gate"] == "exam_v2" for r in metrics["diagnostic_regression_reasons"])
    assert any(r["gate"] == "heldout" for r in metrics["diagnostic_regression_reasons"])
    assert ("exam_v1", 4.0) in timeline
    assert ("exam_v2", 4.0) in timeline

    assert metrics["promoted"] is False
    assert vb._qualified(metrics) is False
    assert vb.model_ready(prior_dir) is True
    assert (prior_dir / "candidate.pt").read_bytes() == prior_bytes

    percents = [p for p, _ in events]
    assert percents == sorted(percents) and len(percents) == len(set(percents))
    assert all(isinstance(p, int) and 0 <= p < 99 for p in percents)
    assert all(isinstance(d, str) and d.strip() and len(d) <= 100 and d.isprintable() and "·" not in d
               and "실제 성공" not in d and "게임 성공" not in d for _, d in events)


def test_train_outcome_regression_vetoes_candidate_even_if_human_timing_improves(tmp_path, monkeypatch):
    root, out, prior_dir, prior_bytes, _ = _setup_outcome_train_env(
        tmp_path, monkeypatch, sufficient_fb=True,
        outcome_prior=0.84, outcome_cand=0.62, outcome_best_epoch=7,
        human_prior=0.50, human_cand=0.92,
        exam_v1_prior=70.0, exam_v1_cand=90.0,
        exam_v2_prior=70.0, exam_v2_cand=90.0,
        cand_promoted=True, prior_promoted=False,
    )
    events = []
    metrics = vp.train(root, out, "cpu", progress=lambda p, d: events.append((p, d)))

    assert metrics["validation_mode"] == "reward_prediction"
    assert metrics["best_epoch"] == 7
    assert metrics["outcome_validation"]["regressed"] is True
    assert metrics["regressed"] is True
    assert metrics["promoted"] is False
    assert metrics["human_regressed"] is False
    assert any(r["gate"] == "outcome" and r["metric"] == "reward_prediction_score"
               for r in metrics["regression_reasons"])
    assert (prior_dir / "candidate.pt").read_bytes() == prior_bytes

    reg_events = [d for p, d in events if p == 97]
    assert len(reg_events) == 1
    assert "보상예측" in reg_events[0]
    assert "실제 성공" not in reg_events[0] and "게임 성공" not in reg_events[0]
    assert len(reg_events[0]) <= 100 and "·" not in reg_events[0]


def test_train_outcome_improved_and_meets_approval_thresholds_promotes(tmp_path, monkeypatch):
    root, out, _, _, _ = _setup_outcome_train_env(
        tmp_path, monkeypatch, sufficient_fb=True,
        outcome_prior=0.65, outcome_cand=0.88, outcome_best_epoch=3,
        human_prior=0.95, human_cand=0.92,
        exam_v1_prior=95.0, exam_v1_cand=90.0,
        exam_v2_prior=95.0, exam_v2_cand=90.0,
        cand_promoted=True, prior_promoted=True,
    )
    metrics = vp.train(root, out, "cpu")
    assert metrics["regressed"] is False
    assert metrics["promoted"] is True
    assert metrics["human_regressed"] is True


def test_train_insufficient_feedback_preserves_demo_only_fallback_and_invents_no_score(tmp_path, monkeypatch):
    root, out, _, _, _ = _setup_outcome_train_env(
        tmp_path, monkeypatch, sufficient_fb=False,
        human_prior=0.80, human_cand=0.65,
        exam_v1_prior=80.0, exam_v1_cand=72.0,
        exam_v2_prior=80.0, exam_v2_cand=72.0,
    )
    metrics = vp.train(root, out, "cpu")

    assert metrics["validation_mode"] == "human_imitation"
    ov = metrics["outcome_validation"]
    assert ov["ready"] is False
    assert ov["score"] is None
    assert ov["positive_score"] is None
    assert ov["negative_score"] is None
    assert ov["previous_score"] is None
    assert ov["regressed"] is False
    assert metrics["feedback_eval_sessions"] == []
    assert metrics["feedback_weight"] <= 0.1
    assert metrics["regressed"] is True
    assert metrics["promoted"] is False
    assert any(r["gate"] == "exam" for r in metrics["regression_reasons"])


def test_train_feedback_eval_never_leaks_into_training_and_exam_integrity_stays_strict(tmp_path, monkeypatch):
    root, out, _, _, _ = _setup_outcome_train_env(
        tmp_path, monkeypatch, sufficient_fb=True,
        outcome_prior=0.60, outcome_cand=0.86, outcome_best_epoch=4,
    )
    extracted_feedback_calls = []
    orig_extract = vp._extract

    def spy_extract(folders, *args, **kwargs):
        if kwargs.get("feedback"):
            extracted_feedback_calls.append(tuple(p.name for p in folders))
        return orig_extract(folders, *args, **kwargs)

    monkeypatch.setattr(vp, "_extract", spy_extract)
    metrics = vp.train(root, out, "cpu")
    assert len(extracted_feedback_calls) == 2
    train_names, eval_names = extracted_feedback_calls
    assert set(train_names).isdisjoint(eval_names)
    assert set(train_names) == set(metrics["feedback_train_sessions"])
    assert set(eval_names) == set(metrics["feedback_eval_sessions"])

    def tampered_exam(*args, **kwargs):
        raise ValueError("Frozen exam checksum mismatch")

    monkeypatch.setattr(vp, "_exam_split", lambda r, p: (
        dict(evaluate=tampered_exam),
        [root / "sessions" / "s_seen", root / "sessions" / "s_fit", root / "sessions" / "s_tune"],
        [root / "sessions" / "s_held"],
        set(),
    ))
    with pytest.raises(ValueError, match="checksum"):
        vp.train(root, out, "cpu")


def test_train_excludes_overlapping_frame_from_prior_seen_feedback_batch(tmp_path, monkeypatch):
    root, out, _, _, _ = _setup_outcome_train_env(
        tmp_path, monkeypatch, sufficient_fb=True,
        outcome_prior=0.60, outcome_cand=0.86, outcome_best_epoch=4,
    )
    leaked_bytes = (root / "vision_feedback" / "api_b1" / "frames" / "fb_0000.jpg").read_bytes()
    b3_frame = root / "vision_feedback" / "api_b3" / "frames" / "fb_0000.jpg"
    b3_frame.write_bytes(leaked_bytes)

    orig_prior = vp._prior

    def prior_with_seen(r):
        policy, report = orig_prior(r)
        updated = dict(report, feedback_train_sessions=["api_b1", "api_b2"], feedback_eval_sessions=[])
        return policy, updated

    monkeypatch.setattr(vp, "_prior", prior_with_seen)
    metrics = vp.train(root, out, "cpu")
    assert metrics["validation_mode"] == "reward_prediction"
    assert set(metrics["feedback_eval_sessions"]) == {"api_b3", "api_b4"}
    assert metrics["outcome_validation"]["total_samples"] == 31


