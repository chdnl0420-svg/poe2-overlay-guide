import hashlib
import json
import os
import socket
import struct
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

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
        img[10:20, 10:20] = [
            (seed * 19 + i) % 256,
            (mtime + i * 5) % 256,
            (len(name) * 17 + i) % 256,
        ]
        (folder / rel).write_bytes(cv2.imencode(".jpg", img)[1].tobytes())
        item = dict(t=float(i) * 0.1, frame=rel, actions=list(row["actions"]), segment=1)
        if "cursor" in row:
            item["cursor"] = row["cursor"]
        lines.append(json.dumps(item))
    manifest = folder / "manifest.jsonl"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf8")
    os.utime(manifest, (mtime, mtime))
    return folder


def _write_feedback_batch(root, name, rows, mtime=200, seed=1):
    folder = root / "vision_feedback" / name
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    lines = []
    for i, row in enumerate(rows):
        rel = f"frames/fb_{i:04d}.jpg"
        img = np.zeros((576, 960, 3), dtype=np.uint8)
        img[30:40, 30:40] = [
            (seed * 31 + i) % 256,
            (mtime + i * 11) % 256,
            (len(name) * 23 + i * 3) % 256,
        ]
        (folder / rel).write_bytes(cv2.imencode(".jpg", img)[1].tobytes())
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


def _human_rows(count=6, *, extra_action=None):
    rows = []
    for i in range(count):
        if i % 3 == 0:
            actions = ["mouse_right"] + ([extra_action] if extra_action else [])
            rows.append(dict(actions=actions, cursor=[0.2, 0.3]))
        elif i % 3 == 1:
            rows.append(dict(actions=["dodge"], cursor=[0.5, 0.5]))
        else:
            rows.append(dict(actions=["move_up", "mouse_right"], cursor=[0.8, 0.7]))
    return rows


def _balanced_fb_rows(n_pos=6, n_neg=6):
    rows = []
    for i in range(n_pos):
        rows.append(dict(actions=["dodge"], reward=1.0 if i % 2 == 0 else 0.75))
    for i in range(n_neg):
        rows.append(dict(actions=["mouse_right"], reward=-1.0 if i % 2 == 0 else -0.75))
    return rows


def _install_prior(base, *, train_sessions, validation_sessions,
                   feedback_train_sessions=None, feedback_eval_sessions=None,
                   promoted=True, keys=None, baseline_keys=("mouse_right",),
                   bias_value=1.5, exam_score=80.0, exam_v2_score=80.0,
                   legacy=False):
    prior_dir = base / "vision-policy"
    prior_dir.mkdir(parents=True, exist_ok=True)
    keys = list(keys or ["dodge", "mouse_right", "move_up"])
    head = vp._MotionHead(keys).eval()
    with torch.no_grad():
        head.out.bias.fill_(bias_value)
    encoder = torch.nn.Linear(1, 1)
    ckpt = prior_dir / "candidate.pt"
    torch.save(dict(keys=keys, encoder=encoder.state_dict(), head=head.state_dict()), ckpt)
    raw = ckpt.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    report = dict(
        train_sessions=list(train_sessions),
        validation_sessions=list(validation_sessions),
        validation_frames=120,
        active_frames=120,
        mouse_frames=40,
        attacks=40,
        dodges=20,
        active_accuracy=0.90 if promoted else 0.60,
        baseline=0.20,
        attack_precision=0.90 if promoted else 0.60,
        attack_recall=0.90 if promoted else 0.60,
        dodge_recall=0.80 if promoted else 0.50,
        cursor_error=0.08 if promoted else 0.25,
        center_error=0.50,
        promoted=promoted,
        regressed=False,
        baseline_keys=list(baseline_keys),
        sha256=sha,
        exam=dict(score=exam_score, exam_id="ex1"),
        exam_v2=dict(ready=True, exam_id="ex2", score=exam_v2_score),
    )
    if not legacy:
        report["feedback_frames"] = 0
        report["feedback_count"] = 0
    if feedback_train_sessions is not None:
        report["feedback_train_sessions"] = list(feedback_train_sessions)
    if feedback_eval_sessions is not None:
        report["feedback_eval_sessions"] = list(feedback_eval_sessions)
    (prior_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return prior_dir, ckpt, report, encoder, head


def _mock_runtime(monkeypatch, root, encoder, head, *,
                  human_prior=0.70, human_cand=0.90,
                  outcome_prior=0.60, outcome_cand=0.85,
                  exam_v1_prior=80.0, exam_v1_cand=85.0,
                  exam_v2_prior=80.0, exam_v2_cand=85.0,
                  cand_promoted=True, v1_excluded=(), v2_excluded=(),
                  heldout_names=("v1",), best_epoch_target=3):
    extracted = []
    fit_calls = []
    encoder_calls = []
    prior_holder = dict(head=head)

    class FakePrior:
        def __init__(self, enc, hd, ks):
            self.net = enc
            self.head = hd
            self.keys = ks

    def fake_prior(r):
        folder = r.resolve().parent / "vision-policy"
        ckpt = folder / "candidate.pt"
        rep = folder / "metrics.json"
        if not ckpt.exists() and not rep.exists():
            return None, None
        m = json.loads(rep.read_text(encoding="utf8"))
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        hd = vp._MotionHead(saved["keys"]).eval()
        hd.load_state_dict(saved["head"])
        prior_holder["head"] = hd
        return FakePrior(encoder, hd, list(saved["keys"])), m

    monkeypatch.setattr(vp, "_prior", fake_prior)
    monkeypatch.setattr(vp, "_device", lambda d: torch.device("cpu"))
    monkeypatch.setattr(vp, "_encoder", lambda pretrained: encoder_calls.append(pretrained) or encoder)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(vp, "_features", lambda net, frames, device: torch.zeros(len(frames), vp.DIM))
    monkeypatch.setattr(vp, "_motion", lambda frame, prev: (torch.zeros(vp._FLOW), prev))

    def fake_exam_eval(r, report, candidate, previous, eval_keys, net, policy_ns):
        return dict(
            score=exam_v1_cand,
            action=exam_v1_cand,
            attack=exam_v1_cand,
            dodge=exam_v1_cand,
            aim=exam_v1_cand,
            previous_score=exam_v1_prior,
            regressed=exam_v1_cand < exam_v1_prior,
            exam_id="ex1",
            frames=6,
        )

    def fake_exam_v2_eval(r, candidate, eval_keys, net, policy_ns):
        return dict(ready=True, exam_id="ex2", score=exam_v2_cand, expected=20, required=20)

    def fake_exam_split(r, prior):
        frozen = []
        for n in heldout_names:
            dst = r / "vision_exam" / "sessions" / n
            src = r / "sessions" / n
            if not dst.exists() and src.exists():
                for item in src.rglob("*"):
                    rel = item.relative_to(src)
                    target = dst / rel
                    if item.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(item.read_bytes())
            frozen.append(dst)
        training, heldout = vp._split(r, prior, frozen)
        return dict(evaluate=fake_exam_eval), training, heldout, set(v1_excluded)

    monkeypatch.setattr(vp, "_exam_split", fake_exam_split)
    monkeypatch.setattr(vp.runpy, "run_path", lambda path, **kw: dict(
        prepare=lambda r: set(v2_excluded),
        evaluate=fake_exam_v2_eval,
    ))

    orig_extract = vp._extract

    def spy_extract(folders, *args, **kwargs):
        names = tuple(p.name for p in folders)
        extracted.append((names, bool(kwargs.get("feedback"))))
        result = orig_extract(folders, *args, **kwargs)
        if not kwargs.get("feedback") and set(names) == set(heldout_names) and result:
            feats, labels, coords = result[0]
            if len(feats) < 120:
                reps = (120 + len(feats) - 1) // len(feats)
                padded_labels = vp._Labels()
                padded_labels.batch = labels.batch
                for _ in range(reps):
                    padded_labels.extend(labels)
                    padded_labels.timestamps.extend(labels.timestamps)
                padded_labels = padded_labels
                del padded_labels[120:]
                del padded_labels.timestamps[120:]
                result = [(
                    feats.repeat((reps, 1))[:120],
                    padded_labels,
                    coords.repeat((reps, 1))[:120],
                )]
        return result

    monkeypatch.setattr(vp, "_extract", spy_extract)

    orig_fit = vp._fit

    def spy_fit(data, keys, model=None, auxiliary=None, *args, **kwargs):
        initial_bias = float(model.out.bias[0].item()) if model is not None else None
        fit_calls.append(dict(
            data_batches=[getattr(labels, "batch", None) for _, labels, _ in data],
            has_auxiliary=auxiliary is not None,
            initial_bias=initial_bias,
            keys=list(keys),
            has_tuning=bool(kwargs.get("tuning")),
            has_outcome_eval=bool(kwargs.get("outcome_eval")),
        ))
        return orig_fit(data, keys, model, auxiliary, *args, **kwargs)

    monkeypatch.setattr(vp, "_fit", spy_fit)

    epoch_box = dict(n=0)

    def fake_step(self):
        epoch_box["n"] += 1
        with torch.no_grad():
            bias = [p for g in self.param_groups for p in g["params"] if p.ndim == 1][-1]
            base_val = float(prior_holder["head"].out.bias[0].item())
            bias.fill_(base_val + float(epoch_box["n"]))

    monkeypatch.setattr(torch.optim.AdamW, "step", fake_step)

    def fake_eval_human(m, eval_keys, data, baseline, *, predictions=None):
        base_val = float(prior_holder["head"].out.bias[0].item())
        cur_val = float(m.out.bias[0].item())
        is_prior = m is prior_holder["head"] or abs(cur_val - base_val) < 1e-4
        tag = int(round(cur_val - base_val))
        val = human_prior if is_prior else (human_cand if tag == best_epoch_target or tag == 20 else 0.55)
        promoted = bool(cand_promoted and not is_prior and val >= 0.85)
        return dict(
            active_accuracy=val,
            baseline=0.20,
            attack_precision=val,
            attack_recall=val,
            dodge_recall=val,
            cursor_error=0.05 if promoted else (1.0 - val),
            center_error=0.50,
            active_frames=120,
            mouse_frames=40,
            predicted_active=120,
            predicted_attacks=40,
            attacks=40,
            dodges=20,
            promoted=promoted,
            approved=False,
            dodge_events=dict(
                expected=20, predicted=20, matched=20, misses=0,
                false_positives=0, precision=1.0, recall=1.0, f1=1.0, insufficient=False,
            ),
        )

    def fake_eval_outcome(m, eval_keys, data):
        base_val = float(prior_holder["head"].out.bias[0].item())
        cur_val = float(m.out.bias[0].item())
        is_prior = m is prior_holder["head"] or abs(cur_val - base_val) < 1e-4
        tag = int(round(cur_val - base_val))
        if is_prior:
            raw = outcome_prior
        elif tag == best_epoch_target:
            raw = outcome_cand
        else:
            raw = 0.50
        pos = sum(1 for _, _, vals in data for v in vals if float(v[0].item()) > 0)
        neg = sum(1 for _, _, vals in data for v in vals if float(v[0].item()) < 0)
        return dict(
            ready=pos > 0 and neg > 0,
            score=round(raw * 100, 2) if pos > 0 and neg > 0 else None,
            raw=raw if pos > 0 and neg > 0 else None,
            positive_score=round(raw * 100, 2) if pos > 0 and neg > 0 else None,
            negative_score=round(raw * 100, 2) if pos > 0 and neg > 0 else None,
            balanced_accuracy=round(raw * 100, 2) if pos > 0 and neg > 0 else None,
            positive_samples=pos,
            negative_samples=neg,
            total_samples=pos + neg,
        )

    monkeypatch.setattr(vp, "_evaluate", fake_eval_human)
    monkeypatch.setattr(vp, "_evaluate_outcome", fake_eval_outcome)
    return dict(extracted=extracted, fit_calls=fit_calls, encoder_calls=encoder_calls, epoch_box=epoch_box)


def _run_bridge_with_policy(tmp_path, monkeypatch, *, cancel=None, manual=None,
                            publish_event=None, on_publish_wait=None,
                            teacher=False, worker_error=None):
    root = tmp_path / "training"
    folder = tmp_path / "vision-policy"
    folder.mkdir(parents=True, exist_ok=True)
    messages = []
    sent = []

    class InlineWorker:
        def __init__(self, mode, worker_cancel=None):
            self.mode = mode
            self.cancel = worker_cancel
            self._stage = tmp_path / f"stage_{len(sent)}_{id(self)}"
            self._stage.mkdir(parents=True, exist_ok=True)
            self._report = None
            self._phase = 0

        def receive(self, timeout):
            if self.cancel is not None and self.cancel.is_set():
                raise InterruptedError()
            if worker_error is not None:
                return dict(worker_error=worker_error)
            if self._phase == 0:
                self._phase = 1
                worker_manual = False if self.mode in ("train_auto", "train_teacher_auto") else None
                worker_teacher = self.mode in ("train_teacher", "train_teacher_auto")
                opts = {}
                if worker_teacher:
                    opts["teacher"] = True
                if worker_manual is not None:
                    opts["manual"] = worker_manual
                report = vp.train(root, self._stage, "cpu", **opts)
                self._report = report
                return report
            return True

        def send(self, data):
            sent.append(data)
            if data == b"C":
                (self._stage / "candidate.pt").replace(folder / "candidate.pt")
                (self._stage / "metrics.json").replace(folder / "metrics.json")

        def close(self):
            pass

    monkeypatch.setattr(vb, "_base", lambda: tmp_path)
    monkeypatch.setattr(vb, "available", lambda: True)
    monkeypatch.setattr(vb, "_Worker", InlineWorker)

    kwargs = {}
    if teacher:
        kwargs["teacher"] = True
    if manual is not None:
        kwargs["manual"] = manual
    if publish_event is not None:
        kwargs["publish_event"] = publish_event
    if on_publish_wait is not None:
        kwargs["on_publish_wait"] = on_publish_wait

    result = vb.train_vision(root, cancel or threading.Event(), messages.append, **kwargs)
    return result, messages, sent


def test_incremental_resumes_accepted_weights_without_refitting_legacy_a(tmp_path, monkeypatch):
    root = tmp_path / "training"
    out = tmp_path / "stage"
    _write_human_session(root, "a1", _human_rows(6), mtime=100, seed=1)
    _write_human_session(root, "a2", _human_rows(6), mtime=101, seed=2)
    _write_human_session(root, "v1", _human_rows(6), mtime=102, seed=3)
    _write_human_session(root, "c1", _human_rows(6, extra_action="skill_1"), mtime=103, seed=4)
    _write_human_session(root, "c2", _human_rows(6), mtime=104, seed=5)
    _write_human_session(root, "vision_exam_dummy", _human_rows(6), mtime=99, seed=6)
    (root / "vision_exam" / "sessions" / "v1").mkdir(parents=True, exist_ok=True)
    for src in (root / "sessions" / "v1").rglob("*"):
        rel = src.relative_to(root / "sessions" / "v1")
        dst = root / "vision_exam" / "sessions" / "v1" / rel
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())

    prior_dir, ckpt, prior_report, encoder, head = _install_prior(
        tmp_path,
        train_sessions=["A1", "a2", "vision_exam_dummy"],
        validation_sessions=["v1"],
        bias_value=1.5,
        legacy=True,
    )
    prior_bytes = ckpt.read_bytes()
    spies = _mock_runtime(monkeypatch, root, encoder, head, heldout_names=("v1",))

    metrics = vp.train(root, out, "cpu")

    assert metrics.get("skipped") is not True
    assert metrics["resumed"] is True
    assert len(spies["fit_calls"]) == 1
    fit_call = spies["fit_calls"][0]
    assert fit_call["initial_bias"] == pytest.approx(1.5)
    assert set(fit_call["data_batches"]).isdisjoint({"a1", "a2", "v1", "vision_exam_dummy"})
    assert set(fit_call["data_batches"]).issubset({"c1", "c2"})
    assert len(fit_call["data_batches"]) == 1
    assert set(metrics["tuning_sessions"]) == {"c1", "c2"} - set(fit_call["data_batches"])
    assert set(metrics["train_sessions"]) == {"A1", "a2", "vision_exam_dummy", "c1", "c2"}
    assert metrics["validation_sessions"] == ["v1"]
    assert "skill_1" in fit_call["keys"]
    human_extracts = [names for names, fb in spies["extracted"] if not fb]
    assert all("a1" not in names and "a2" not in names for names in human_extracts)
    assert metrics["incremental"]["mode"] == "incremental"
    assert set(metrics["incremental"]["attempt_sessions"]) == {"c1", "c2"}
    assert ckpt.read_bytes() == prior_bytes


def test_no_new_data_skips_without_reprocessing_old_recordings(tmp_path, monkeypatch):
    root = tmp_path / "training"
    out = tmp_path / "stage"
    _write_human_session(root, "a1", _human_rows(6), mtime=100, seed=1)
    _write_human_session(root, "a2", _human_rows(6), mtime=101, seed=2)
    _write_human_session(root, "v1", _human_rows(6), mtime=102, seed=3)

    prior_dir, ckpt, prior_report, encoder, head = _install_prior(
        tmp_path,
        train_sessions=["A1", "a2"],
        validation_sessions=["v1"],
        legacy=True,
    )
    prior_bytes = ckpt.read_bytes()
    prior_metrics_raw = (prior_dir / "metrics.json").read_bytes()
    spies = _mock_runtime(monkeypatch, root, encoder, head, heldout_names=("v1",))

    events = []
    report = vp.train(root, out, "cpu", progress=lambda p, d: events.append((p, d)))

    assert report["skipped"] is True
    assert report["skip_reason"] == "no_new_data"
    assert spies["extracted"] == []
    assert spies["fit_calls"] == []
    assert spies["encoder_calls"] == []
    assert not (out / "candidate.pt").exists()
    assert (out / "metrics.json").is_file()
    assert ckpt.read_bytes() == prior_bytes
    assert (prior_dir / "metrics.json").read_bytes() == prior_metrics_raw
    assert all(isinstance(p, int) and 0 <= p < 99 and "·" not in d for p, d in events)

    result, messages, sent = _run_bridge_with_policy(tmp_path, monkeypatch)
    assert "유지했습니다" in result
    assert sent == []
    assert ckpt.read_bytes() == prior_bytes
    assert (prior_dir / "metrics.json").read_bytes() == prior_metrics_raw
    assert not (prior_dir / "vision_quarantine.json").exists()
    assert all("·" not in m for m in messages)


def test_feedback_only_incremental_batch_preserves_reward_objective_and_skips_old_data(tmp_path, monkeypatch):
    root = tmp_path / "training"
    out = tmp_path / "stage"
    _write_human_session(root, "a1", _human_rows(6), mtime=100, seed=1)
    _write_human_session(root, "v1", _human_rows(6), mtime=101, seed=2)
    _write_feedback_batch(root, "api_a1", _balanced_fb_rows(6, 6), mtime=200, seed=1)
    _write_feedback_batch(root, "api_e1", _balanced_fb_rows(8, 8), mtime=201, seed=2)
    _write_feedback_batch(root, "api_e2", _balanced_fb_rows(8, 8), mtime=202, seed=3)
    _write_feedback_batch(root, "api_c1", _balanced_fb_rows(6, 6), mtime=203, seed=4)

    prior_dir, ckpt, prior_report, encoder, head = _install_prior(
        tmp_path,
        train_sessions=["a1"],
        validation_sessions=["v1"],
        feedback_train_sessions=["api_a1"],
        feedback_eval_sessions=["api_e1", "api_e2"],
        baseline_keys=("dodge",),
        bias_value=1.25,
    )
    spies = _mock_runtime(
        monkeypatch,
        root,
        encoder,
        head,
        heldout_names=("v1",),
        outcome_prior=0.60,
        outcome_cand=0.86,
        human_prior=0.90,
        human_cand=0.70,
        exam_v1_prior=85.0,
        exam_v1_cand=75.0,
        exam_v2_prior=85.0,
        exam_v2_cand=75.0,
        cand_promoted=False,
        best_epoch_target=4,
    )

    metrics = vp.train(root, out, "cpu")

    assert metrics.get("skipped") is not True
    assert metrics["incremental"]["mode"] == "feedback_only"
    assert metrics["validation_mode"] == "reward_prediction"
    assert metrics["outcome_validation"]["ready"] is True
    assert metrics["outcome_validation"]["regressed"] is False
    assert metrics["regressed"] is False
    assert metrics["best_epoch"] == 4
    assert metrics["feedback_weight"] == pytest.approx(1.0)
    assert metrics["train_frames"] == 0
    assert metrics["train_sessions"] == ["a1"]
    assert metrics["baseline_keys"] == ["dodge"] or metrics["baseline_keys"] == ("dodge",)
    assert set(metrics["feedback_train_sessions"]) == {"api_a1", "api_c1"}
    assert set(metrics["feedback_eval_sessions"]) == {"api_e1", "api_e2"}
    assert len(spies["fit_calls"]) == 1
    assert spies["fit_calls"][0]["data_batches"] == []
    assert spies["fit_calls"][0]["has_auxiliary"] is True
    assert spies["fit_calls"][0]["has_outcome_eval"] is True
    assert spies["fit_calls"][0]["initial_bias"] == pytest.approx(1.25)

    fb_extracts = [names for names, fb in spies["extracted"] if fb]
    assert all("api_a1" not in names for names in fb_extracts)
    assert ("api_c1",) in fb_extracts
    human_extracts = [names for names, fb in spies["extracted"] if not fb]
    assert all("a1" not in names for names in human_extracts)


def test_feedback_only_tiny_batch_without_eval_split_stays_functional(tmp_path, monkeypatch):
    root = tmp_path / "training"
    out = tmp_path / "stage"
    _write_human_session(root, "a1", _human_rows(6), mtime=100, seed=1)
    _write_human_session(root, "v1", _human_rows(6), mtime=101, seed=2)
    _write_feedback_batch(root, "api_tiny", _balanced_fb_rows(3, 2), mtime=201, seed=1)

    _, _, _, encoder, head = _install_prior(
        tmp_path,
        train_sessions=["a1"],
        validation_sessions=["v1"],
        promoted=False,
        bias_value=1.5,
    )
    spies = _mock_runtime(monkeypatch, root, encoder, head, heldout_names=("v1",), cand_promoted=False)

    metrics = vp.train(root, out, "cpu")
    assert metrics.get("skipped") is not True
    assert metrics["incremental"]["mode"] == "feedback_only"
    assert metrics["validation_mode"] == "human_imitation"
    assert metrics["tuning_fallback"] is True
    assert metrics["feedback_train_sessions"] == ["api_tiny"]
    assert metrics["feedback_eval_sessions"] == []
    assert spies["fit_calls"][0]["has_auxiliary"] is True


@pytest.mark.parametrize("rejection_kind", ["regressed", "unqualified"])
def test_rejection_quarantines_b_without_editing_a_and_keeps_b_out_of_c(tmp_path, monkeypatch, rejection_kind):
    root = tmp_path / "training"
    _write_human_session(root, "a1", _human_rows(6), mtime=100, seed=1)
    _write_human_session(root, "v1", _human_rows(6), mtime=101, seed=2)
    _write_human_session(root, "b1", _human_rows(6), mtime=102, seed=3)
    _write_human_session(root, "b2", _human_rows(6), mtime=103, seed=4)

    prior_dir, ckpt, prior_a, encoder, head = _install_prior(
        tmp_path,
        train_sessions=["a1"],
        validation_sessions=["v1"],
        promoted=True,
        bias_value=1.5,
    )
    sha_a = prior_a["sha256"]
    a_ckpt_bytes = ckpt.read_bytes()
    a_metrics_bytes = (prior_dir / "metrics.json").read_bytes()

    if rejection_kind == "regressed":
        _mock_runtime(
            monkeypatch, root, encoder, head, heldout_names=("v1",),
            human_prior=0.90, human_cand=0.70, exam_v1_prior=85.0, exam_v1_cand=70.0,
            cand_promoted=False,
        )
    else:
        _mock_runtime(
            monkeypatch, root, encoder, head, heldout_names=("v1",),
            human_prior=0.60, human_cand=0.75, exam_v1_prior=70.0, exam_v1_cand=75.0,
            exam_v2_prior=70.0, exam_v2_cand=75.0, cand_promoted=False,
        )

    res_b, _, sent_b = _run_bridge_with_policy(tmp_path, monkeypatch)
    assert "유지했습니다" in res_b
    assert sent_b == []
    assert ckpt.read_bytes() == a_ckpt_bytes
    assert (prior_dir / "metrics.json").read_bytes() == a_metrics_bytes

    q_path = prior_dir / "vision_quarantine.json"
    assert q_path.is_file()
    q_data = json.loads(q_path.read_text(encoding="utf8"))
    assert len(q_data["batches"]) == 1
    assert set(q_data["batches"][0]["sessions"]) == {"b1", "b2"}
    assert q_data["batches"][0]["rejected_baselines"] == [sha_a]

    assert (root / "sessions" / "b1" / "manifest.jsonl").is_file()
    assert (root / "sessions" / "b2" / "manifest.jsonl").is_file()

    _write_human_session(root, "c1", _human_rows(6), mtime=104, seed=5)
    _write_human_session(root, "c2", _human_rows(6), mtime=105, seed=6)
    spies_c = _mock_runtime(
        monkeypatch, root, encoder, head, heldout_names=("v1",),
        human_prior=0.70, human_cand=0.92, exam_v1_prior=80.0, exam_v1_cand=88.0,
        exam_v2_prior=80.0, exam_v2_cand=88.0, cand_promoted=True,
    )

    res_c, _, sent_c = _run_bridge_with_policy(tmp_path, monkeypatch)
    assert "학습 완료" in res_c
    assert sent_c == [b"C"]
    assert all("b1" not in names and "b2" not in names for names, fb in spies_c["extracted"] if not fb)
    assert set(spies_c["fit_calls"][0]["data_batches"]).issubset({"c1", "c2"})

    published_c = json.loads((prior_dir / "metrics.json").read_text(encoding="utf8"))
    assert set(published_c["train_sessions"]) == {"a1", "c1", "c2"}
    assert "b1" not in published_c["train_sessions"] and "b2" not in published_c["train_sessions"]
    assert published_c["sha256"] != sha_a

    q_after_c = json.loads(q_path.read_text(encoding="utf8"))
    assert len(q_after_c["batches"]) == 1
    assert set(q_after_c["batches"][0]["sessions"]) == {"b1", "b2"}
    assert q_after_c["batches"][0]["rejected_baselines"] == [sha_a]


def test_interrupted_and_error_runs_do_not_quarantine_sessions(tmp_path, monkeypatch):
    root = tmp_path / "training"
    _write_human_session(root, "a1", _human_rows(6), mtime=100, seed=1)
    _write_human_session(root, "v1", _human_rows(6), mtime=101, seed=2)
    _write_human_session(root, "b1", _human_rows(6), mtime=102, seed=3)

    prior_dir, ckpt, prior_a, encoder, head = _install_prior(
        tmp_path,
        train_sessions=["a1"],
        validation_sessions=["v1"],
        promoted=True,
        bias_value=1.5,
    )
    q_path = prior_dir / "vision_quarantine.json"

    _mock_runtime(monkeypatch, root, encoder, head, heldout_names=("v1",), cand_promoted=True)
    cancel_err = threading.Event()
    res_err, _, sent_err = _run_bridge_with_policy(
        tmp_path, monkeypatch, cancel=cancel_err,
        worker_error=dict(stage="train", exception="RuntimeError"),
    )
    assert "실패" in res_err
    assert sent_err == []
    assert not q_path.exists()

    cancel_mid = threading.Event()
    pub = threading.Event()

    def cancel_on_wait():
        cancel_mid.set()
        pub.set()

    res_cancel, _, sent_cancel = _run_bridge_with_policy(
        tmp_path, monkeypatch, cancel=cancel_mid,
        publish_event=pub, on_publish_wait=cancel_on_wait,
    )
    assert "중지" in res_cancel
    assert sent_cancel == []
    assert not q_path.exists()

    spies_next = _mock_runtime(monkeypatch, root, encoder, head, heldout_names=("v1",), cand_promoted=True)
    res_ok, _, sent_ok = _run_bridge_with_policy(tmp_path, monkeypatch)
    assert "학습 완료" in res_ok
    assert sent_ok == [b"C"]
    assert spies_next["fit_calls"][0]["data_batches"] == ["b1"]


def test_manual_isolated_deferred_retry_once_per_new_baseline_and_auto_skips(tmp_path, monkeypatch):
    root = tmp_path / "training"
    _write_human_session(root, "a1", _human_rows(6), mtime=100, seed=1)
    _write_human_session(root, "v1", _human_rows(6), mtime=101, seed=2)
    _write_human_session(root, "b1", _human_rows(6), mtime=102, seed=3)

    prior_dir, ckpt, prior_a, encoder, head = _install_prior(
        tmp_path,
        train_sessions=["a1"],
        validation_sessions=["v1"],
        promoted=True,
        bias_value=1.5,
    )
    sha_a = prior_a["sha256"]

    _mock_runtime(
        monkeypatch, root, encoder, head, heldout_names=("v1",),
        human_prior=0.90, human_cand=0.65, exam_v1_prior=85.0, exam_v1_cand=70.0,
        cand_promoted=False,
    )
    res_b_reject, _, _ = _run_bridge_with_policy(tmp_path, monkeypatch)
    assert "성능 하락" in res_b_reject

    spies_same = _mock_runtime(monkeypatch, root, encoder, head, heldout_names=("v1",), cand_promoted=True)
    res_same, _, sent_same = _run_bridge_with_policy(tmp_path, monkeypatch, manual=True)
    assert "유지했습니다" in res_same
    assert sent_same == []
    assert spies_same["fit_calls"] == []

    _write_human_session(root, "c1", _human_rows(6), mtime=103, seed=4)
    _mock_runtime(monkeypatch, root, encoder, head, heldout_names=("v1",), cand_promoted=True)
    res_c, _, sent_c = _run_bridge_with_policy(tmp_path, monkeypatch)
    assert "학습 완료" in res_c and sent_c == [b"C"]
    sha_ac = json.loads((prior_dir / "metrics.json").read_text(encoding="utf8"))["sha256"]
    assert sha_ac != sha_a

    spies_auto = _mock_runtime(monkeypatch, root, encoder, head, heldout_names=("v1",), cand_promoted=True)
    res_auto, _, sent_auto = _run_bridge_with_policy(tmp_path, monkeypatch, manual=False)
    assert "유지했습니다" in res_auto
    assert sent_auto == []
    assert spies_auto["fit_calls"] == []

    bg_flag = root / "vision_background.flag"
    bg_flag.touch()
    try:
        spies_bg = _mock_runtime(monkeypatch, root, encoder, head, heldout_names=("v1",), cand_promoted=True)
        res_bg, _, sent_bg = _run_bridge_with_policy(tmp_path, monkeypatch)
        assert "유지했습니다" in res_bg
        assert sent_bg == []
        assert spies_bg["fit_calls"] == []
    finally:
        bg_flag.unlink(missing_ok=True)

    spies_retry_fail = _mock_runtime(
        monkeypatch, root, encoder, head, heldout_names=("v1",),
        human_prior=0.90, human_cand=0.65, exam_v1_prior=85.0, exam_v1_cand=70.0,
        cand_promoted=False,
    )
    res_retry1, _, sent_retry1 = _run_bridge_with_policy(tmp_path, monkeypatch, manual=True)
    assert "성능 하락" in res_retry1
    assert sent_retry1 == []
    assert spies_retry_fail["fit_calls"][0]["data_batches"] == ["b1"]

    q_after_fail = json.loads((prior_dir / "vision_quarantine.json").read_text(encoding="utf8"))
    assert set(q_after_fail["batches"][0]["rejected_baselines"]) == {sha_a, sha_ac}

    spies_retry_dup = _mock_runtime(monkeypatch, root, encoder, head, heldout_names=("v1",), cand_promoted=True)
    res_retry2, _, sent_retry2 = _run_bridge_with_policy(tmp_path, monkeypatch, manual=True)
    assert "유지했습니다" in res_retry2
    assert sent_retry2 == []
    assert spies_retry_dup["fit_calls"] == []

    _write_human_session(root, "d1", _human_rows(6), mtime=104, seed=5)
    spies_d = _mock_runtime(monkeypatch, root, encoder, head, heldout_names=("v1",), cand_promoted=True)
    res_d, _, sent_d = _run_bridge_with_policy(tmp_path, monkeypatch)
    assert "학습 완료" in res_d and sent_d == [b"C"]
    assert spies_d["fit_calls"][0]["data_batches"] == ["d1"]

    spies_retry_ok = _mock_runtime(monkeypatch, root, encoder, head, heldout_names=("v1",), cand_promoted=True)
    res_retry_ok, _, sent_retry_ok = _run_bridge_with_policy(tmp_path, monkeypatch, manual=True)
    assert "학습 완료" in res_retry_ok
    assert sent_retry_ok == [b"C"]
    assert spies_retry_ok["fit_calls"][0]["data_batches"] == ["b1"]

    final_metrics = json.loads((prior_dir / "metrics.json").read_text(encoding="utf8"))
    assert set(final_metrics["train_sessions"]) == {"a1", "c1", "d1", "b1"}
    q_final = json.loads((prior_dir / "vision_quarantine.json").read_text(encoding="utf8"))
    assert q_final["batches"] == []


def test_multiple_quarantined_batches_retry_separately_never_mixed(tmp_path, monkeypatch):
    root = tmp_path / "training"
    _write_human_session(root, "a1", _human_rows(6), mtime=100, seed=1)
    _write_human_session(root, "v1", _human_rows(6), mtime=101, seed=2)
    prior_dir, ckpt, prior_a, encoder, head = _install_prior(
        tmp_path, train_sessions=["a1"], validation_sessions=["v1"], promoted=True, bias_value=1.5,
    )

    _write_human_session(root, "b1", _human_rows(6), mtime=102, seed=3)
    _mock_runtime(
        monkeypatch, root, encoder, head, heldout_names=("v1",),
        human_prior=0.90, human_cand=0.65, exam_v1_prior=85.0, exam_v1_cand=70.0, cand_promoted=False,
    )
    assert "성능 하락" in _run_bridge_with_policy(tmp_path, monkeypatch)[0]

    _write_human_session(root, "b2", _human_rows(6), mtime=103, seed=4)
    spies_b2 = _mock_runtime(
        monkeypatch, root, encoder, head, heldout_names=("v1",),
        human_prior=0.90, human_cand=0.65, exam_v1_prior=85.0, exam_v1_cand=70.0, cand_promoted=False,
    )
    assert "성능 하락" in _run_bridge_with_policy(tmp_path, monkeypatch)[0]
    assert spies_b2["fit_calls"][0]["data_batches"] == ["b2"]

    _write_human_session(root, "c1", _human_rows(6), mtime=104, seed=5)
    spies_c = _mock_runtime(monkeypatch, root, encoder, head, heldout_names=("v1",), cand_promoted=True)
    assert "학습 완료" in _run_bridge_with_policy(tmp_path, monkeypatch)[0]
    assert spies_c["fit_calls"][0]["data_batches"] == ["c1"]

    spies_r1 = _mock_runtime(
        monkeypatch, root, encoder, head, heldout_names=("v1",),
        human_prior=0.90, human_cand=0.65, exam_v1_prior=85.0, exam_v1_cand=70.0, cand_promoted=False,
    )
    assert "성능 하락" in _run_bridge_with_policy(tmp_path, monkeypatch, manual=True)[0]
    assert spies_r1["fit_calls"][0]["data_batches"] == ["b1"]

    spies_r2 = _mock_runtime(
        monkeypatch, root, encoder, head, heldout_names=("v1",),
        human_prior=0.90, human_cand=0.65, exam_v1_prior=85.0, exam_v1_cand=70.0, cand_promoted=False,
    )
    assert "성능 하락" in _run_bridge_with_policy(tmp_path, monkeypatch, manual=True)[0]
    assert spies_r2["fit_calls"][0]["data_batches"] == ["b2"]

    spies_r3 = _mock_runtime(monkeypatch, root, encoder, head, heldout_names=("v1",), cand_promoted=True)
    res_r3, _, sent_r3 = _run_bridge_with_policy(tmp_path, monkeypatch, manual=True)
    assert "유지했습니다" in res_r3 and sent_r3 == [] and spies_r3["fit_calls"] == []


def test_tiny_single_fresh_session_and_excluded_fresh_keep_old_model_safe(tmp_path, monkeypatch):
    root = tmp_path / "training"
    out = tmp_path / "stage"
    _write_human_session(root, "a1", _human_rows(6), mtime=100, seed=1)
    _write_human_session(root, "v1", _human_rows(6), mtime=101, seed=2)
    dup_session = _write_human_session(root, "dup_only", _human_rows(3), mtime=102, seed=3)

    prior_dir, ckpt, prior_a, encoder, head = _install_prior(
        tmp_path, train_sessions=["a1"], validation_sessions=["v1"], promoted=True, bias_value=1.5,
    )
    excluded = {
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (dup_session / "frames").glob("*.jpg")
    }
    spies_dup = _mock_runtime(
        monkeypatch, root, encoder, head, heldout_names=("v1",), v2_excluded=excluded,
    )

    rep_dup = vp.train(root, out, "cpu")
    assert rep_dup["skipped"] is True
    assert rep_dup["skip_reason"] == "no_usable_frames"
    assert spies_dup["fit_calls"] == []
    assert not (out / "candidate.pt").exists()

    _write_human_session(root, "tiny_one", _human_rows(4), mtime=103, seed=4)
    spies_tiny = _mock_runtime(
        monkeypatch, root, encoder, head, heldout_names=("v1",), v2_excluded=excluded, cand_promoted=True,
    )
    rep_tiny = vp.train(root, out, "cpu")
    assert rep_tiny.get("skipped") is not True
    assert rep_tiny["tuning_sessions"] == []
    assert rep_tiny["tuning_fallback"] is True
    assert spies_tiny["fit_calls"][0]["data_batches"] == ["tiny_one"]


def test_bridge_auto_mode_and_child_skip_publish_contract(tmp_path, monkeypatch):
    namespace = {"_features": None}
    exec("def train(root, stage, device, **kwargs): return kwargs", namespace)
    progress = object()
    assert vb._train_policy(namespace, tmp_path, tmp_path, None, progress) == dict(progress=progress)
    assert vb._train_policy(namespace, tmp_path, tmp_path, None, progress, manual=False) == dict(
        progress=progress, manual=False,
    )
    assert vb._limits("train_auto") == vb._limits("train")
    assert vb._limits("train_teacher_auto") == vb._limits("train_teacher")

    launch = Mock()
    launch.return_value.receive.return_value = dict(
        skipped=True, skip_reason="deferred_auto_skipped", regressed=False, promoted=True,
    )
    monkeypatch.setattr(vb, "_base", lambda: tmp_path)
    monkeypatch.setattr(vb, "available", lambda: True)
    monkeypatch.setattr(vb, "_Worker", launch)
    cancel = threading.Event()
    res = vb.train_vision(tmp_path / "training", cancel, lambda _: None, manual=False)
    launch.assert_called_once_with("train_auto", cancel)
    assert "유지했습니다" in res
    launch.return_value.send.assert_not_called()


def test_child_main_skip_and_publish_over_loopback(tmp_path, monkeypatch):
    import ctypes
    import runpy
    import sys
    import urllib.request

    base = tmp_path / "base"
    folder = base / "vision-policy"
    folder.mkdir(parents=True)
    (folder / "candidate.pt").write_bytes(b"old-weights")
    (folder / "metrics.json").write_text(json.dumps(dict(sha256="old")), encoding="utf8")

    def run_child_once(mode_name, fake_train_fn, *, send_commit=False):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        nonce = b"\xab" * 32
        received = []
        child_exit = []

        orig_connect = socket.socket.connect
        orig_connect_ex = socket.socket.connect_ex
        orig_create_conn = socket.create_connection
        orig_urlopen = urllib.request.urlopen
        orig_env = dict(os.environ)

        def parent_thread():
            conn, _ = listener.accept()
            try:
                assert conn.recv(32) == nonce
                conn.sendall(b"A")
                hdr = conn.recv(4)
                size, = struct.unpack("!I", hdr)
                payload = bytearray()
                while len(payload) < size:
                    payload.extend(conn.recv(size - len(payload)))
                msg = json.loads(payload.decode("utf8"))
                received.append(msg)
                if send_commit:
                    conn.sendall(b"K")
                    conn.sendall(b"C")
                    hdr2 = conn.recv(4)
                    size2, = struct.unpack("!I", hdr2)
                    received.append(json.loads(conn.recv(size2).decode("utf8")))
            finally:
                conn.close()
                listener.close()

        t = threading.Thread(target=parent_thread, daemon=True)
        t.start()
        try:
            monkeypatch.setattr(vb, "_base", lambda: base)
            monkeypatch.setattr(vb, "_elevated", lambda: False)
            monkeypatch.setattr(vb.os, "_exit", lambda code: None)
            monkeypatch.setattr(
                vb.sys,
                "flags",
                SimpleNamespace(
                    isolated=True,
                    verbose=0,
                    utf8_mode=1,
                    ignore_environment=1,
                    no_site=0,
                    optimize=0,
                    dont_write_bytecode=1,
                ),
                raising=False,
            )
            monkeypatch.setattr(vb.sys, "argv", ["vision_bridge.py", str(port), nonce.hex(), mode_name, "policy.py"])
            monkeypatch.chdir(base)
            monkeypatch.setattr(ctypes.windll.kernel32, "SetDllDirectoryW", lambda _: 1)
            policy_ns = {"_features": None, "_impl": fake_train_fn}
            exec("def train(root, stage, device, progress=None, **kwargs): return _impl(root, stage, device, progress=progress, **kwargs)", policy_ns)
            monkeypatch.setattr(runpy, "run_path", lambda script: policy_ns)
            try:
                vb._child_main()
            except SystemExit as exc:
                child_exit.append(exc.code)
        finally:
            os.environ.clear()
            os.environ.update(orig_env)
            socket.socket.connect = orig_connect
            socket.socket.connect_ex = orig_connect_ex
            socket.create_connection = orig_create_conn
            urllib.request.urlopen = orig_urlopen
            if str(folder / "packages") in sys.path:
                sys.path.remove(str(folder / "packages"))
        t.join(5)
        return received, child_exit

    seen_kwargs = []

    def fake_skip_train(root, stage, device, progress=None, **kwargs):
        seen_kwargs.append(kwargs)
        rep = dict(skipped=True, skip_reason="deferred_auto_skipped", regressed=False, promoted=True)
        (stage / "metrics.json").write_text(json.dumps(rep), encoding="utf8")
        return rep

    skip_msgs, skip_exit = run_child_once("train_auto", fake_skip_train, send_commit=False)
    assert seen_kwargs == [dict(manual=False)]
    assert skip_exit == [0]
    assert skip_msgs[0]["skipped"] is True
    assert (folder / "candidate.pt").read_bytes() == b"old-weights"

    def fake_publish_train(root, stage, device, progress=None, **kwargs):
        (stage / "candidate.pt").write_bytes(b"new-weights")
        rep = dict(promoted=True, regressed=False, train_sessions=["a1", "c1"], validation_sessions=["v1"])
        (stage / "metrics.json").write_text(json.dumps(rep), encoding="utf8")
        return rep

    pub_msgs, pub_exit = run_child_once("train", fake_publish_train, send_commit=True)
    assert pub_exit == []
    assert pub_msgs[1] is True
    assert (folder / "candidate.pt").read_bytes() == b"new-weights"
    published = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
    assert published["sha256"] == hashlib.sha256(b"new-weights").hexdigest()


def test_feedback_only_rejection_quarantines_and_retries_isolated_after_c(tmp_path, monkeypatch):
    root = tmp_path / "training"
    _write_human_session(root, "a1", _human_rows(6), mtime=100, seed=1)
    _write_human_session(root, "v1", _human_rows(6), mtime=101, seed=2)
    _write_feedback_batch(root, "api_a1", _balanced_fb_rows(6, 6), mtime=200, seed=1)
    _write_feedback_batch(root, "api_e1", _balanced_fb_rows(8, 8), mtime=201, seed=2)
    _write_feedback_batch(root, "api_e2", _balanced_fb_rows(8, 8), mtime=202, seed=3)
    _write_feedback_batch(root, "api_b_bad", _balanced_fb_rows(6, 6), mtime=203, seed=4)

    prior_dir, ckpt, prior_a, encoder, head = _install_prior(
        tmp_path,
        train_sessions=["a1"],
        validation_sessions=["v1"],
        feedback_train_sessions=["api_a1"],
        feedback_eval_sessions=["api_e1", "api_e2"],
        promoted=True,
        bias_value=1.5,
    )
    sha_a = prior_a["sha256"]

    _mock_runtime(
        monkeypatch, root, encoder, head, heldout_names=("v1",),
        outcome_prior=0.85, outcome_cand=0.55, cand_promoted=True,
    )
    res_bad, _, sent_bad = _run_bridge_with_policy(tmp_path, monkeypatch)
    assert "성능 하락" in res_bad and sent_bad == []
    q_data = json.loads((prior_dir / "vision_quarantine.json").read_text(encoding="utf8"))
    assert len(q_data["batches"]) == 1
    assert q_data["batches"][0]["sessions"] == []
    assert q_data["batches"][0]["feedback_sessions"] == ["api_b_bad"]
    assert q_data["batches"][0]["rejected_baselines"] == [sha_a]

    _write_feedback_batch(root, "api_c_good", _balanced_fb_rows(6, 6), mtime=204, seed=5)
    spies_c = _mock_runtime(
        monkeypatch, root, encoder, head, heldout_names=("v1",),
        outcome_prior=0.60, outcome_cand=0.88, cand_promoted=True,
    )
    res_c, _, sent_c = _run_bridge_with_policy(tmp_path, monkeypatch)
    assert "학습 완료" in res_c and sent_c == [b"C"]
    fb_c = [names for names, fb in spies_c["extracted"] if fb]
    assert all("api_b_bad" not in names and "api_a1" not in names for names in fb_c)
    pub_c = json.loads((prior_dir / "metrics.json").read_text(encoding="utf8"))
    assert "api_b_bad" not in pub_c["feedback_train_sessions"]
    assert "api_c_good" in pub_c["feedback_train_sessions"]

    spies_retry = _mock_runtime(
        monkeypatch, root, encoder, head, heldout_names=("v1",),
        outcome_prior=0.60, outcome_cand=0.90, cand_promoted=True,
    )
    res_retry, _, sent_retry = _run_bridge_with_policy(tmp_path, monkeypatch, manual=True)
    assert "학습 완료" in res_retry and sent_retry == [b"C"]
    fb_retry = [names for names, fb in spies_retry["extracted"] if fb]
    assert ("api_b_bad",) in fb_retry
    assert all("api_c_good" not in names and "api_a1" not in names for names in fb_retry)
    pub_final = json.loads((prior_dir / "metrics.json").read_text(encoding="utf8"))
    assert {"api_a1", "api_c_good", "api_b_bad"}.issubset(set(pub_final["feedback_train_sessions"]))
    q_final = json.loads((prior_dir / "vision_quarantine.json").read_text(encoding="utf8"))
    assert q_final["batches"] == []


