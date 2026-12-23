import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from play_runtime import vision_exam as ve
from play_runtime import vision_policy as vp


def _write_session(root, name, rows, mtime=100):
    folder = root / "sessions" / name
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    img = np.zeros((576, 960, 3), dtype=np.uint8)
    lines = []
    for i, row in enumerate(rows):
        rel = f"frames/f_{i:04d}.jpg"
        frame_img = img.copy()
        frame_img[0, 0] = [(mtime + i) % 256, (i * 7) % 256, (len(name) * 13) % 256]
        raw = cv2.imencode(".jpg", frame_img)[1].tobytes()
        (folder / rel).write_bytes(raw)
        item = dict(t=float(i) * 0.1, frame=rel, actions=list(row["actions"]), segment=1)
        if "cursor" in row:
            item["cursor"] = row["cursor"]
        lines.append(json.dumps(item))
    manifest = folder / "manifest.jsonl"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf8")
    os.utime(manifest, (mtime, mtime))
    return folder


def _sample_rows(kind="full", count=6):
    rows = []
    for i in range(count):
        if kind == "full":
            if i % 3 == 0:
                rows.append(dict(actions=["mouse_right"], cursor=[0.2, 0.3]))
            elif i % 3 == 1:
                rows.append(dict(actions=["dodge"], cursor=[0.5, 0.5]))
            else:
                rows.append(dict(actions=["move_up", "mouse_right"], cursor=[0.8, 0.7]))
        elif kind == "move":
            rows.append(dict(actions=["move_up"]))
        elif kind == "idle":
            rows.append(dict(actions=[]))
        elif kind == "attack":
            rows.append(dict(actions=["mouse_right"], cursor=[0.25, 0.75]))
    return rows


def test_composite_score_matches_exam_and_ignores_unavailable_fairly():
    full = dict(
        active_accuracy=0.8,
        attack_precision=0.5,
        attack_recall=1.0,
        dodge_recall=0.5,
        cursor_error=0.2,
        active_frames=50,
        attacks=20,
        dodges=10,
        mouse_frames=20,
    )
    comp = vp._composite(full)
    exam_score = ve._score(full)
    assert comp["score"] == exam_score["score"]
    assert comp["action"] == exam_score["action"]
    assert comp["attack"] == exam_score["attack"]
    assert comp["dodge"] == exam_score["dodge"]
    assert comp["aim"] == exam_score["aim"]

    partial = dict(
        active_accuracy=0.8,
        attack_precision=0.6,
        attack_recall=0.6,
        dodge_recall=0.0,
        cursor_error=None,
        active_frames=40,
        attacks=10,
        dodges=0,
        mouse_frames=0,
    )
    partial_comp = vp._composite(partial)
    expected = round((40 * 0.8 + 25 * 0.6) * 100 / 65, 2)
    assert partial_comp["score"] == expected
    assert partial_comp["dodge"] is None
    assert partial_comp["aim"] is None

    empty = dict(
        active_accuracy=0.0,
        attack_precision=0.0,
        attack_recall=0.0,
        dodge_recall=0.0,
        cursor_error=None,
        active_frames=0,
        attacks=0,
        dodges=0,
        mouse_frames=0,
    )
    assert vp._composite(empty)["score"] is None


def test_select_tuning_sessions_deterministic_representative_and_prefers_unseen(tmp_path):
    root = tmp_path / "training"
    s_seen_rich = _write_session(root, "s_seen_rich", _sample_rows("full", 9), mtime=100)
    s_move_only = _write_session(root, "s_move_only", _sample_rows("move", 9), mtime=101)
    s_unseen_rich = _write_session(root, "s_unseen_rich", _sample_rows("full", 6), mtime=102)
    s_unseen_attack = _write_session(root, "s_unseen_attack", _sample_rows("attack", 6), mtime=103)
    training = [s_seen_rich, s_move_only, s_unseen_rich, s_unseen_attack]

    fit1, tune1 = vp._select_tuning_sessions(training, None, set())
    fit2, tune2 = vp._select_tuning_sessions(training, None, set())
    assert fit1 == fit2 and tune1 == tune2
    assert len(tune1) == 1
    assert tune1[0] == s_seen_rich
    assert set(fit1).isdisjoint(tune1)
    assert set(fit1) | set(tune1) == set(training)

    prior = dict(train_sessions=["s_seen_rich", "s_move_only"], validation_sessions=["held"])
    fit_c, tune_c = vp._select_tuning_sessions(training, prior, set())
    assert tune_c == [s_unseen_rich]
    assert set(fit_c) == {s_seen_rich, s_move_only, s_unseen_attack}

    prior_all_seen = dict(
        train_sessions=[p.name for p in training],
        validation_sessions=["held"],
    )
    fit_seen, tune_seen = vp._select_tuning_sessions(training, prior_all_seen, set())
    assert tune_seen == [s_seen_rich]
    assert set(fit_seen).isdisjoint(tune_seen)

    excluded = {
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (s_unseen_rich / "frames").glob("*.jpg")
    }
    fit_ex, tune_ex = vp._select_tuning_sessions(training, prior, excluded)
    assert tune_ex == [s_unseen_attack]
    assert s_unseen_rich not in tune_ex

    fit_tiny, tune_tiny = vp._select_tuning_sessions([s_seen_rich], prior, set())
    assert fit_tiny == [s_seen_rich]
    assert tune_tiny == []


def test_fit_selects_early_best_epoch_and_restores_head_snapshot(monkeypatch):
    keys = ["dodge", "mouse_right"]

    class DummyHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.step_val = torch.nn.Parameter(torch.zeros(1))

        def forward(self, features, state=None):
            n = features.shape[:-1]
            out = torch.zeros(*n, len(keys) + 2, device=features.device)
            out = out + self.step_val
            return out, state

    model = DummyHead()
    train_labels = vp._Labels()
    train_labels.extend([["mouse_right"], ["dodge"]])
    train_data = [(torch.zeros(2, 1), train_labels, torch.full((2, 2), 0.5))]
    tune_labels = vp._Labels()
    tune_labels.extend([["mouse_right"], ["dodge"]])
    tune_data = [(torch.zeros(2, 1), tune_labels, torch.full((2, 2), 0.5))]

    epoch_counter = dict(n=0)

    def fake_step(self):
        epoch_counter["n"] += 1
        with torch.no_grad():
            model.step_val.fill_(float(epoch_counter["n"]))

    monkeypatch.setattr(torch.optim.AdamW, "step", fake_step)

    target_scores = {e: 50.0 + (40.0 if e == 4 else (20.0 - e)) for e in range(1, 21)}

    def fake_evaluate(m, eval_keys, data, baseline):
        assert not m.training
        assert data is tune_data
        epoch = int(round(float(m.step_val.item())))
        s = target_scores[epoch] / 100.0
        return dict(
            active_accuracy=s,
            baseline=0.1,
            attack_precision=s,
            attack_recall=s,
            dodge_recall=s,
            cursor_error=1.0 - s,
            center_error=0.5,
            active_frames=10,
            mouse_frames=10,
            predicted_active=10,
            predicted_attacks=5,
            attacks=5,
            dodges=5,
            promoted=False,
            approved=False,
            dodge_events=dict(expected=1, predicted=1, matched=1, misses=0,
                              false_positives=0, precision=1.0, recall=1.0, f1=1.0,
                              insufficient=True),
        )

    monkeypatch.setattr(vp, "_evaluate", fake_evaluate)
    selection = {}
    seen_epochs = []
    returned = vp._fit(
        train_data,
        keys,
        model,
        on_epoch=seen_epochs.append,
        tuning=tune_data,
        selection=selection,
    )
    assert returned is model
    assert not model.training
    assert seen_epochs == list(range(1, 21))
    assert selection["best_epoch"] == 4
    assert selection["best_epoch_score"] == pytest.approx(90.0)
    assert selection["last_epoch_score"] == pytest.approx(50.0)
    assert selection["tuning_fallback"] is False
    assert len(selection["epoch_scores"]) == 20
    assert [e["epoch"] for e in selection["epoch_scores"]] == list(range(1, 21))
    assert float(model.step_val.item()) == pytest.approx(4.0)


def _setup_fake_train_env(tmp_path, monkeypatch, *, prior_score=0.5, exam_v1_score=80.0,
                          exam_v2_score=None, best_epoch_target=5, tiny=False, idle_tune=False):
    root = tmp_path / "training"
    out = tmp_path / "stage"
    prior_dir = tmp_path / "vision-policy"
    prior_dir.mkdir(parents=True, exist_ok=True)

    s_seen = _write_session(root, "s_seen", _sample_rows("idle" if idle_tune else "full", 6), mtime=100)
    s_held = _write_session(root, "s_held", _sample_rows("full", 6), mtime=105)
    if tiny:
        training = [s_seen]
    else:
        s_fit = _write_session(root, "s_unseen_fit", _sample_rows("idle" if idle_tune else "move", 6), mtime=101)
        s_tune = _write_session(root, "s_unseen_tune", _sample_rows("idle" if idle_tune else "full", 6), mtime=102)
        training = [s_seen, s_fit, s_tune]
    heldout = [s_held]

    fb = root / "vision_feedback" / "api_fb"
    (fb / "frames").mkdir(parents=True)
    fb_img = np.full((576, 960, 3), 12, dtype=np.uint8)
    (fb / "frames/f.jpg").write_bytes(cv2.imencode(".jpg", fb_img)[1].tobytes())
    (fb / "manifest.jsonl").write_text(
        json.dumps(dict(t=0.0, frame="frames/f.jpg", actions=["dodge"], reward=1.0)) + "\n",
        encoding="utf8",
    )

    keys = ["dodge", "mouse_right"]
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
        sha256=hashlib.sha256(prior_bytes).hexdigest(),
        exam=dict(score=80.0, exam_id="ex1"),
        exam_v2=dict(ready=True, exam_id="ex2", score=80.0),
    )
    prior_metrics_path = prior_dir / "metrics.json"
    prior_metrics_path.write_text(json.dumps(prior_report), encoding="utf8")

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
            score=exam_v1_score,
            action=exam_v1_score,
            attack=exam_v1_score,
            dodge=exam_v1_score,
            aim=exam_v1_score,
            previous_score=80.0,
            regressed=exam_v1_score < 80.0,
            exam_id="ex1",
            frames=6,
        )

    def fake_exam_v2_eval(r, candidate, eval_keys, net, policy_ns):
        timeline.append(("exam_v2", float(candidate.out.bias[0].item())))
        score = 85.0 if exam_v2_score is None else exam_v2_score
        return dict(ready=True, exam_id="ex2", score=score, expected=20, required=20)

    monkeypatch.setattr(vp, "_exam_split", lambda r, p: (
        dict(evaluate=fake_exam_eval), training, heldout, set()
    ))
    monkeypatch.setattr(vp.runpy, "run_path", lambda path, **kw: dict(
        prepare=lambda r: set(),
        evaluate=fake_exam_v2_eval,
    ))

    orig_extract = vp._extract

    def tracked_extract(folders, *args, **kwargs):
        names = [p.name for p in folders]
        timeline.append(("extract", tuple(names), bool(kwargs.get("feedback"))))
        return orig_extract(folders, *args, **kwargs)

    monkeypatch.setattr(vp, "_extract", tracked_extract)

    epoch_box = dict(n=0)

    def fake_step(self):
        epoch_box["n"] += 1
        with torch.no_grad():
            bias = [p for g in self.param_groups for p in g["params"] if p.ndim == 1][-1]
            bias.fill_(float(epoch_box["n"]))

    monkeypatch.setattr(torch.optim.AdamW, "step", fake_step)

    def fake_evaluate(m, eval_keys, data, baseline, *, predictions=None):
        is_prior = m is prior_head
        tag = "prior" if is_prior else int(round(float(m.out.bias[0].item())))
        labels = [row for _, rows, _ in data for row in rows]
        active = sum(bool(r) for r in labels)
        attacks = sum("mouse_right" in r for r in labels)
        dodges = sum("dodge" in r for r in labels)
        mouse = attacks
        timeline.append(("evaluate", tag, len(labels), active))
        if is_prior:
            val = prior_score
        elif tag == best_epoch_target:
            val = 0.92
        else:
            val = 0.60
        return dict(
            active_accuracy=val if active else 0.0,
            baseline=0.1,
            attack_precision=val if attacks else 0.0,
            attack_recall=val if attacks else 0.0,
            dodge_recall=val if dodges else 0.0,
            cursor_error=(1.0 - val) if mouse else None,
            center_error=0.5 if mouse else None,
            active_frames=active,
            mouse_frames=mouse,
            predicted_active=active,
            predicted_attacks=attacks,
            attacks=attacks,
            dodges=dodges,
            promoted=False,
            approved=False,
            dodge_events=dict(expected=dodges, predicted=dodges, matched=dodges,
                              misses=0, false_positives=0, precision=1.0,
                              recall=1.0, f1=1.0, insufficient=True),
        )

    monkeypatch.setattr(vp, "_evaluate", fake_evaluate)
    return root, out, prior_dir, prior_bytes, timeline


def test_train_best_epoch_heldout_exam_separation_and_diagnosis(tmp_path, monkeypatch):
    root, out, prior_dir, prior_bytes, timeline = _setup_fake_train_env(
        tmp_path, monkeypatch, prior_score=0.5, exam_v1_score=85.0, exam_v2_score=85.0,
        best_epoch_target=5,
    )
    events = []
    metrics = vp.train(root, out, "cpu", progress=lambda p, d: events.append((p, d)))

    assert metrics["best_epoch"] == 5
    assert metrics["best_epoch_score"] == pytest.approx(92.0)
    assert metrics["last_epoch_score"] == pytest.approx(60.0)
    assert metrics["tuning_fallback"] is False
    assert metrics["tuning_sessions"] == ["s_unseen_tune"]
    assert metrics["tuning_frames"] == 6
    assert len(metrics["epoch_scores"]) == 20
    assert metrics["regressed"] is False
    assert metrics["regression_reasons"] == []
    assert metrics["prior_baseline"]["active_accuracy"] == pytest.approx(0.5)
    assert metrics["prior_baseline"]["composite_score"] == pytest.approx(50.0)
    assert metrics["prior_baseline"]["tuning_score"] == pytest.approx(50.0)
    assert metrics["prior_baseline"]["exam_score"] == pytest.approx(80.0)
    assert metrics["prior_baseline"]["exam_v2_score"] == pytest.approx(80.0)

    extract_order = [item for item in timeline if item[0] == "extract"]
    assert len(extract_order) == 4
    assert extract_order[0] == ("extract", ("s_unseen_fit",), False)
    assert extract_order[1] == ("extract", ("s_unseen_tune",), False)
    assert extract_order[2] == ("extract", ("api_fb",), True)
    assert extract_order[3] == ("extract", ("s_held",), False)
    assert all("s_seen" not in names for _, names, _ in extract_order)
    assert metrics["train_frames"] == 6
    assert metrics["train_sessions"] == ["s_seen", "s_unseen_fit", "s_unseen_tune"]
    assert metrics["incremental"]["mode"] == "incremental"
    assert metrics["incremental"]["fit_sessions"] == ["s_unseen_fit"]
    assert metrics["incremental"]["skipped_accepted_sessions"] == 1

    held_idx = timeline.index(("extract", ("s_held",), False))
    evals_before_held = [item for item in timeline[:held_idx] if item[0] == "evaluate"]
    assert len(evals_before_held) == 20
    assert [item[1] for item in evals_before_held] == list(range(1, 21))

    after_held = timeline[held_idx + 1:]
    assert ("exam_v1", 5.0) in after_held
    assert ("exam_v2", 5.0) in after_held
    held_evals = [item for item in after_held if item[0] == "evaluate"]
    assert held_evals[0][1] == 5

    saved = torch.load(out / "candidate.pt", map_location="cpu", weights_only=True)
    assert float(saved["head"]["out.bias"][0].item()) == pytest.approx(5.0)
    assert saved["keys"] == ["dodge", "mouse_right", "move_up"]
    assert (prior_dir / "candidate.pt").read_bytes() == prior_bytes

    percents = [p for p, _ in events]
    assert percents == sorted(percents)
    assert len(percents) == len(set(percents))
    assert all(isinstance(p, int) and 0 <= p < 99 for p in percents)
    assert all(isinstance(d, str) and d.strip() and len(d) <= 100 and d.isprintable() and "·" not in d
               for _, d in events)
    assert any("5회차" in d for _, d in events)


def test_train_regression_reasons_and_strict_safeguards_intact(tmp_path, monkeypatch):
    root, out, prior_dir, prior_bytes, _ = _setup_fake_train_env(
        tmp_path, monkeypatch, prior_score=0.95, exam_v1_score=75.0, exam_v2_score=70.0,
        best_epoch_target=6,
    )
    events = []
    metrics = vp.train(root, out, "cpu", progress=lambda p, d: events.append((p, d)))

    assert metrics["best_epoch"] == 6
    assert metrics["regressed"] is True
    assert metrics["promoted"] is False
    assert (prior_dir / "candidate.pt").read_bytes() == prior_bytes

    gates_metrics = {(r["gate"], r["metric"]) for r in metrics["regression_reasons"]}
    assert ("heldout", "active_accuracy") in gates_metrics
    assert ("heldout", "attack_precision") in gates_metrics
    assert ("heldout", "attack_recall") in gates_metrics
    assert ("heldout", "dodge_recall") in gates_metrics
    assert ("heldout", "cursor_error") in gates_metrics
    assert ("exam", "score") in gates_metrics
    assert ("exam_v2", "score") in gates_metrics
    assert all(r["detail"] for r in metrics["regression_reasons"])

    reg_events = [d for p, d in events if p == 97]
    assert len(reg_events) == 1
    assert "6회차" in reg_events[0]
    assert "고정시험" in reg_events[0]
    assert "새시험" in reg_events[0]
    assert len(reg_events[0]) <= 100 and "·" not in reg_events[0]


@pytest.mark.parametrize("case", ["single_session", "idle_tuning"])
def test_train_tiny_dataset_graceful_fallback(tmp_path, monkeypatch, case):
    root, out, _, _, _ = _setup_fake_train_env(
        tmp_path,
        monkeypatch,
        prior_score=0.5,
        exam_v1_score=85.0,
        exam_v2_score=85.0,
        best_epoch_target=5,
        tiny=(case == "single_session"),
        idle_tune=(case == "idle_tuning"),
    )
    metrics = vp.train(root, out, "cpu")
    assert metrics["tuning_fallback"] is True
    assert metrics["best_epoch"] == 20
    assert metrics["best_epoch_score"] is None
    if case == "single_session":
        assert metrics["tuning_sessions"] == []
        assert metrics["tuning_frames"] == 0
        assert metrics["epoch_scores"] == []
    saved = torch.load(out / "candidate.pt", map_location="cpu", weights_only=True)
    assert float(saved["head"]["out.bias"][0].item()) == pytest.approx(20.0)
