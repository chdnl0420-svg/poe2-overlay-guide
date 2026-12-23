import ast
import hashlib
import json
import os
from pathlib import Path
import threading

import numpy as np
import pytest

try:
    import torch
    import cv2
except ImportError:
    torch = None
    cv2 = None

from play_runtime import vision_companions as companions

_NEED_TORCH = pytest.mark.skipif(
    torch is None or cv2 is None,
    reason="requires detector-lab torch/cv2 environment",
)


def _encode_jpg(frame: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError("Failed to encode test frame")
    return buf.tobytes()


def _make_frame(kind: str, seed: int, cursor_xy=None, label_xywh=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = rng.integers(12, 32, size=(120, 200, 3), dtype=np.uint8)
    if kind == "inventory":
        frame[15:105, 118:192] = (45, 70, 140)
    elif kind == "inventory+stash":
        frame[15:105, 118:192] = (45, 70, 140)
        frame[15:105, 8:82] = (140, 95, 40)
    elif kind == "observation":
        frame[10:110, 20:180] = (40, 125, 65)
    elif kind in ("loot_before", "loot_click", "loot_after"):
        frame[10:110, 10:190] = (25, 30, 40)
        if label_xywh is not None and kind != "loot_after":
            lx, ly, lw, lh = label_xywh
            x0 = max(0, int(lx * 200 / 960))
            y0 = max(0, int(ly * 120 / 576))
            x1 = min(200, max(x0 + 8, int((lx + lw) * 200 / 960)))
            y1 = min(120, max(y0 + 6, int((ly + lh) * 120 / 576)))
            color = (30, 220, 235) if kind == "loot_before" else (245, 245, 245)
            frame[y0:y1, x0:x1] = color
    if cursor_xy is not None:
        cx = min(195, max(4, int(cursor_xy[0] * 200)))
        cy = min(115, max(4, int(cursor_xy[1] * 120)))
        frame[cy - 3:cy + 4, cx - 3:cx + 4] = (250, 250, 250)
    return frame


def _write_recording(rec_root: Path, name: str, rows_and_bytes: list) -> list[str]:
    folder = rec_root / name
    frames_dir = folder / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    digests = []
    for idx, (row, jpg_bytes) in enumerate(rows_and_bytes):
        rel = f"frames/{idx:08d}.jpg"
        (folder / rel).write_bytes(jpg_bytes)
        digests.append(hashlib.sha256(jpg_bytes).hexdigest())
        entry = dict(row, frame=rel)
        lines.append(json.dumps(entry))
    (folder / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return digests


def _write_sidecar(training_root: Path, points_by_digest: dict[str, int]) -> Path:
    payload = {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": dict(points_by_digest),
        "total_points": sum(points_by_digest.values()),
    }
    path = training_root / "vision_ui_economy_weights.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _setup_fake_companions_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    base = tmp_path / "Poe2Guide"
    py = base / "detector-lab/.venv/Scripts/pythonw.exe"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_bytes(b"")
    torch_init = base / "detector-lab/.venv/Lib/site-packages/torch/__init__.py"
    torch_init.parent.mkdir(parents=True, exist_ok=True)
    torch_init.write_text("", encoding="utf-8")
    tv_init = base / "vision-policy/packages/torchvision/__init__.py"
    tv_init.parent.mkdir(parents=True, exist_ok=True)
    tv_init.write_text("", encoding="utf-8")
    training = base / "training"
    training.mkdir(parents=True, exist_ok=True)
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "vision_companions.py",
        "vision_ui_exam.py",
        "vision_nav_exam.py",
        "vision_quest_exam.py",
    ):
        (scripts_dir / name).write_text("print('{}')\n", encoding="utf-8")
    monkeypatch.setattr(companions, "_script_dir", lambda: scripts_dir)
    monkeypatch.setattr(companions.sys, "platform", "win32")
    return training, scripts_dir


@_NEED_TORCH
def test_ui_economy_sidecar_validation_rejects_malformed_tampered_blank_combat_links(tmp_path, monkeypatch):
    from play_runtime import vision_ui_exam as uie

    training = tmp_path / "training"
    rec_root = training / "ui_recordings"
    rec_root.mkdir(parents=True)

    d1, d2, d3 = "a" * 64, "b" * 64, "c" * 64

    weights, status, digest = uie._load_ui_economy_weights(rec_root, rec_root)
    assert weights == {}
    assert status == "missing"
    assert digest is None

    (training / "vision_economy_weights.json").write_text(
        json.dumps({"version": 1, "points_per_exalted": 1000, "points_by_digest": {d1: 2000}, "total_points": 2000}),
        encoding="utf-8",
    )
    weights, status, _ = uie._load_ui_economy_weights(rec_root, rec_root)
    assert weights == {}
    assert status == "missing"

    (rec_root / "vision_ui_economy_weights.json").write_text(
        json.dumps({"version": 1, "points_per_exalted": 1000, "points_by_digest": {d1: 2000}, "total_points": 2000}),
        encoding="utf-8",
    )
    weights, status, _ = uie._load_ui_economy_weights(rec_root, rec_root)
    assert weights == {}
    assert status == "missing"

    sidecar = training / "vision_ui_economy_weights.json"
    sidecar.write_text("", encoding="utf-8")
    assert uie._load_ui_economy_weights(rec_root, rec_root)[:2] == ({}, "empty")

    sidecar.write_text("   \n\t  ", encoding="utf-8")
    assert uie._load_ui_economy_weights(rec_root, rec_root)[:2] == ({}, "empty")

    sidecar.write_text(
        json.dumps({"version": 1, "points_per_exalted": 1000, "points_by_digest": {}, "total_points": 0}),
        encoding="utf-8",
    )
    assert uie._load_ui_economy_weights(rec_root, rec_root)[:2] == ({}, "empty")

    valid = {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d1: 1000, d2: -2000, d3: 3000},
        "total_points": 2000,
    }
    sidecar.write_text(json.dumps(valid), encoding="utf-8")
    loaded_direct, status_direct, sha_direct = uie._load_ui_economy_weights(rec_root, rec_root)
    loaded_parent, status_parent, sha_parent = uie._load_ui_economy_weights(training, rec_root)
    assert loaded_direct == {d1: 1000, d2: -2000, d3: 3000}
    assert loaded_parent == loaded_direct
    assert status_direct == "valid"
    assert status_parent == "valid"
    assert sha_direct == sha_parent
    assert isinstance(sha_direct, str) and len(sha_direct) == 64

    bad_payloads = [
        dict(valid, total_points=1000),
        dict(valid, version=2),
        dict(valid, version=True),
        dict(valid, points_per_exalted=500),
        dict(valid, points_per_exalted=1000.0),
        dict(valid, extra=1),
        {"version": 1, "points_per_exalted": 1000, "points_by_digest": {d1: 0}, "total_points": 0},
        {"version": 1, "points_per_exalted": 1000, "points_by_digest": {d1: 1500}, "total_points": 1500},
        {"version": 1, "points_per_exalted": 1000, "points_by_digest": {d1: -500}, "total_points": -500},
        {"version": 1, "points_per_exalted": 1000, "points_by_digest": {d1: 1000.0}, "total_points": 1000},
        {"version": 1, "points_per_exalted": 1000, "points_by_digest": {d1: True}, "total_points": 1},
        {"version": 1, "points_per_exalted": 1000, "points_by_digest": {"A" * 64: 1000}, "total_points": 1000},
        {"version": 1, "points_per_exalted": 1000, "points_by_digest": {"": 1000}, "total_points": 1000},
        {"version": 1, "points_per_exalted": 1000, "points_by_digest": {"short": 1000}, "total_points": 1000},
        {"version": 1, "points_per_exalted": 1000, "points_by_digest": {d1: 10**9}, "total_points": 10**9},
        {"version": 1, "points_per_exalted": 1000, "points_by_digest": {d1: -10**9}, "total_points": -10**9},
    ]
    for bad in bad_payloads:
        sidecar.write_text(json.dumps(bad), encoding="utf-8")
        loaded, st, sha = uie._load_ui_economy_weights(rec_root, rec_root)
        assert loaded == {}
        assert st == "invalid"
        assert sha is None

    sidecar.write_text(
        '{"version":1,"points_per_exalted":1000,"points_by_digest":{"'
        + d1
        + '":1000,"'
        + d1
        + '":1000},"total_points":2000}',
        encoding="utf-8",
    )
    assert uie._load_ui_economy_weights(rec_root, rec_root) == ({}, "invalid", None)

    sidecar.write_text(json.dumps(valid), encoding="utf-8")
    alias = training / "hardlink_ui_econ.json"
    os.link(sidecar, alias)
    try:
        assert uie._load_ui_economy_weights(rec_root, rec_root) == ({}, "invalid", None)
    finally:
        alias.unlink()

    assert uie._load_ui_economy_weights(rec_root, rec_root)[0] == {d1: 1000, d2: -2000, d3: 3000}

    monkeypatch.setattr(uie, "_ECONOMY_MAX_FILE_BYTES", 32)
    assert uie._load_ui_economy_weights(rec_root, rec_root) == ({}, "invalid", None)


@_NEED_TORCH
def test_economy_weight_bounded_monotone_and_symmetric():
    from play_runtime import vision_ui_exam as uie

    assert uie._economy_weight(0) == 0.0
    w1 = uie._economy_weight(1000)
    w3 = uie._economy_weight(3000)
    w10 = uie._economy_weight(10000)
    w100 = uie._economy_weight(100000)
    assert 6.0 < w1 < w3 < w10 < w100 <= 32.0
    assert uie._economy_weight(-1000) == pytest.approx(w1)
    assert uie._economy_weight(-3000) == pytest.approx(w3)


@_NEED_TORCH
def test_click_economy_loss_signed_gradients_nonnegative_and_stable():
    from play_runtime import vision_ui_exam as uie

    def probe(logits_vals, chosen_btn, pts):
        logits = torch.tensor([[logits_vals]], dtype=torch.float32, requires_grad=True)
        btn = torch.tensor([[chosen_btn]], dtype=torch.long)
        ep = torch.tensor([[pts]], dtype=torch.float32)
        loss = uie._click_economy_loss(logits, btn, ep, denom=torch.tensor(1.0))
        loss.backward()
        return float(loss.item()), logits.grad[0, 0].detach().clone()

    l_p1, g_p1 = probe([0.0, 0.0, 0.0], 1, 1000.0)
    l_p3, g_p3 = probe([0.0, 0.0, 0.0], 1, 3000.0)
    assert l_p1 > 0.0 and l_p3 > l_p1
    assert g_p1[1].item() < 0.0
    assert g_p3[1].item() < g_p1[1].item()

    l_p_rmb, g_p_rmb = probe([0.0, 0.0, 0.0], 2, 1000.0)
    assert l_p_rmb > 0.0
    assert g_p_rmb[2].item() < 0.0
    assert g_p_rmb[1].item() > 0.0

    l_n1, g_n1 = probe([0.0, 0.0, 0.0], 1, -1000.0)
    l_n3, g_n3 = probe([0.0, 0.0, 0.0], 1, -3000.0)
    assert l_n1 > 0.0 and l_n3 > l_n1
    assert g_n1[1].item() > 0.0
    assert g_n3[1].item() > g_n1[1].item()

    l_none, g_none = probe([0.0, 0.0, 0.0], 0, 3000.0)
    assert l_none == 0.0
    assert g_none.abs().sum().item() == 0.0

    for extreme_logits in ([-100.0, 100.0, -100.0], [100.0, -100.0, 100.0], [50.0, 50.0, 50.0], [-1000.0, 1000.0, -1000.0]):
        for pts in (1000.0, -1000.0, -100000.0):
            val, grad = probe(extreme_logits, 1, pts)
            assert np.isfinite(val) and val >= 0.0
            assert torch.isfinite(grad).all()
            if pts < 0:
                assert val <= uie._ECONOMY_WEIGHT_MAX * uie._ECONOMY_NEG_LOSS_CAP + 1e-4


@_NEED_TORCH
def test_train_model_applies_signed_credit_to_click_head_only(monkeypatch):
    from play_runtime import vision_ui_exam as uie

    class ProbeNet(torch.nn.Module):
        def __init__(self, num_contexts: int, num_buttons: int = 3):
            super().__init__()
            self.ctx_p = torch.nn.Parameter(torch.zeros(1, uie.WINDOW_SIZE, num_contexts))
            self.click_p = torch.nn.Parameter(torch.zeros(1, uie.WINDOW_SIZE, num_buttons))
            self.xy_p = torch.nn.Parameter(torch.full((1, uie.WINDOW_SIZE, 2), 0.5))
            self.soft_p = torch.nn.Parameter(torch.full((1, uie.WINDOW_SIZE, 2), 0.5))

        def forward(self, x, state=None):
            b, t = x.shape[:2]
            return (
                self.ctx_p[:b, :t],
                self.click_p[:b, :t],
                self.xy_p[:b, :t],
                self.soft_p[:b, :t],
                state,
            )

    monkeypatch.setattr(uie, "UIVisionSequenceNet", ProbeNet)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self: None)

    def run_single(btn_idx: int, econ_pts: int):
        rec = uie.FrameRecord(
            recording="r0",
            frame_rel="frames/00000000.jpg",
            image_path=Path("dummy.jpg"),
            sha256="1" * 64,
            t=1.0,
            order=0,
            context="inventory",
            has_interaction=True,
            button_index=btn_idx,
            has_cursor=True,
            cursor_xy=(0.7, 0.4),
            ctrl=False,
            label_xywh=None,
        )
        encoded = [
            {
                "recording": "r0",
                "records": [rec],
                "x": torch.zeros(1, 6, uie.IMG_HEIGHT, uie.IMG_WIDTH),
                "ctx": torch.tensor([0], dtype=torch.long),
                "btn": torch.tensor([btn_idx], dtype=torch.long),
                "inter_mask": torch.tensor([True]),
                "cursor_mask": torch.tensor([True]),
                "cursor_xy": torch.tensor([[0.7, 0.4]], dtype=torch.float32),
                "click_mask": torch.tensor([btn_idx > 0]),
                "econ_points": torch.tensor([float(econ_pts)], dtype=torch.float32),
            }
        ]
        captured = {}
        orig_clip = torch.nn.utils.clip_grad_norm_

        def spy_clip(params, max_norm):
            plist = list(params)
            if not captured:
                captured["ctx"] = plist[0].grad[0, 0].detach().clone()
                captured["click"] = plist[1].grad[0, 0].detach().clone()
                captured["xy"] = plist[2].grad[0, 0].detach().clone()
                captured["soft"] = plist[3].grad[0, 0].detach().clone()
            return orig_clip(plist, max_norm)

        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy_clip)
        uie._train_model(encoded, [], ["inventory"], {}, torch.device("cpu"))
        return captured

    g_base = run_single(1, 0)
    g_pos1 = run_single(1, 1000)
    g_pos3 = run_single(1, 3000)
    g_neg1 = run_single(1, -1000)
    g_neg3 = run_single(1, -3000)

    assert g_pos1["click"][1].item() < g_base["click"][1].item() < 0.0
    assert g_pos3["click"][1].item() < g_pos1["click"][1].item()
    assert g_neg1["click"][1].item() > 0.0
    assert g_neg3["click"][1].item() > g_neg1["click"][1].item()

    for other in (g_pos1, g_pos3, g_neg1, g_neg3):
        torch.testing.assert_close(other["ctx"], g_base["ctx"])
        torch.testing.assert_close(other["xy"], g_base["xy"])
        torch.testing.assert_close(other["soft"], g_base["soft"])

    g_nonclick_base = run_single(0, 0)
    g_nonclick_econ = run_single(0, 3000)
    for k in ("ctx", "click", "xy", "soft"):
        torch.testing.assert_close(g_nonclick_econ[k], g_nonclick_base[k])


@_NEED_TORCH
def test_build_windows_prevents_amplification_across_overlapping_windows_and_duplicates():
    from play_runtime import vision_ui_exam as uie

    def make_item(name: str, digests: list[str], points: list[float]):
        n = len(digests)
        recs = [
            uie.FrameRecord(
                recording=name,
                frame_rel=f"frames/{i:08d}.jpg",
                image_path=Path(f"{name}_{i}.jpg"),
                sha256=digests[i],
                t=float(i) * 0.1,
                order=i,
                context="inventory",
                has_interaction=True,
                button_index=1,
                has_cursor=True,
                cursor_xy=(0.5, 0.5),
                ctrl=False,
                label_xywh=None,
            )
            for i in range(n)
        ]
        return {
            "recording": name,
            "records": recs,
            "x": torch.zeros(n, 6, uie.IMG_HEIGHT, uie.IMG_WIDTH),
            "ctx": torch.zeros(n, dtype=torch.long),
            "btn": torch.ones(n, dtype=torch.long),
            "inter_mask": torch.ones(n, dtype=torch.bool),
            "cursor_mask": torch.ones(n, dtype=torch.bool),
            "cursor_xy": torch.full((n, 2), 0.5, dtype=torch.float32),
            "click_mask": torch.ones(n, dtype=torch.bool),
            "econ_points": torch.tensor(points, dtype=torch.float32),
        }

    d_shared = "9" * 64
    digests_a = [f"{i:064x}" for i in range(1, 7)]
    digests_a[2] = d_shared
    points_a = [0.0, 0.0, 2000.0, 0.0, -1000.0, 0.0]

    digests_b = [d_shared, f"{99:064x}"]
    points_b = [2000.0, 0.0]

    windows = uie._build_windows(
        [make_item("a", digests_a, points_a), make_item("b", digests_b, points_b)],
        window_size=4,
        stride=2,
    )
    econ = windows["econ_points"]
    nonzero_vals = econ[econ.ne(0)].tolist()
    assert sorted(nonzero_vals) == [-1000.0, 2000.0]
    assert len(nonzero_vals) == 2


@_NEED_TORCH
def test_run_late_confirmation_once_filters_and_accurate_reporting(tmp_path, monkeypatch):
    from play_runtime import vision_ui_exam as uie

    training = tmp_path / "training"
    rec_root = training / "ui_recordings"
    out_dir = tmp_path / "out_ui"
    rec_root.mkdir(parents=True)

    seed = 500
    rec_digests: dict[str, list[str]] = {}
    for i in range(10):
        seq = []
        for step in range(4):
            cx, cy = 0.72 + 0.03 * (step % 2), 0.42 + 0.04 * (i % 3)
            buttons = ["mouse_left"] if step in (1, 2) else []
            frame = _make_frame("inventory", seed, (cx, cy))
            seed += 1
            seq.append((
                dict(t=100.0 + step * 0.1, cursor=[cx, cy], buttons=buttons, ctrl=False, context=["inventory"]),
                _encode_jpg(frame),
            ))
        rec_digests[f"inv_{i:02d}"] = _write_recording(rec_root, f"inv_{i:02d}", seq)

    seen_calls = []

    def fast_train(fit_encoded, tuning_encoded, contexts, baselines, device):
        fit_econ = {}
        for item in fit_encoded:
            ep = item["econ_points"].tolist()
            for rec, val in zip(item["records"], ep):
                if val != 0.0:
                    fit_econ[rec.sha256] = val
        tuning_has_econ = any(
            "econ_points" in item and bool(item["econ_points"].ne(0).any())
            for item in tuning_encoded
        )
        seen_calls.append({"fit_econ": fit_econ, "tuning_has_econ": tuning_has_econ})
        model = uie.UIVisionSequenceNet(num_contexts=len(contexts), num_buttons=len(uie.BUTTON_CLASSES))
        model.eval()
        return model, {
            "epochs": 1,
            "best_epoch": 1,
            "best_tuning_score": 0.5 if tuning_encoded else None,
            "selection_mode": "tuning_recordings" if tuning_encoded else "last_epoch_fallback",
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "history": [{"epoch": 1, "train_loss": 1.0}],
        }

    monkeypatch.setattr(uie, "_train_model", fast_train)

    run1 = uie.run(rec_root, out_dir, device="cpu")
    assert run1["economy"]["sidecar_status"] == "missing"
    assert run1["economy"]["applied_events"] == 0
    assert run1["economy"]["net_points"] == 0
    assert run1["economy"]["scored_digests"] == []
    assert seen_calls[-1]["fit_econ"] == {}
    assert seen_calls[-1]["tuning_has_econ"] is False

    fit_recs = run1["splits"]["fit_recordings"]
    tuning_recs = run1["splits"]["tuning_recordings"]
    exam_recs = run1["splits"]["exam_recordings"]
    assert len(fit_recs) >= 2 and len(tuning_recs) >= 1 and len(exam_recs) >= 1

    fit_a = fit_recs[0]
    fit_b = fit_recs[1]
    d_pos = rec_digests[fit_a][1]
    d_neg = rec_digests[fit_a][2]
    d_nonclick = rec_digests[fit_a][0]
    d_later = rec_digests[fit_b][1]
    d_tuning = rec_digests[tuning_recs[0]][1]
    d_exam = rec_digests[exam_recs[0]][1]
    d_unseen = "f" * 64

    dup_jpg = (rec_root / fit_a / "frames" / "00000001.jpg").read_bytes()
    blank_jpg = _encode_jpg(np.zeros((120, 200, 3), dtype=np.uint8))
    d_blank = hashlib.sha256(blank_jpg).hexdigest()
    synth_jpg = _encode_jpg(_make_frame("inventory", 8888, (0.75, 0.5)))
    d_synth = hashlib.sha256(synth_jpg).hexdigest()

    _write_recording(
        rec_root,
        "inv_extra_filters",
        [
            (dict(t=200.0, cursor=[0.72, 0.42], buttons=["mouse_left"], ctrl=False, context=["inventory"]), dup_jpg),
            (dict(t=200.1, cursor=[0.72, 0.42], buttons=["mouse_left"], ctrl=False, context=["inventory"]), blank_jpg),
            (dict(t=200.2, cursor=[0.75, 0.50], buttons=["mouse_left"], ctrl=False, context=["inventory"], synthetic=True), synth_jpg),
            (dict(t=200.3, cursor=[0.74, 0.45], buttons=[], ctrl=False, context=["inventory"]), _encode_jpg(_make_frame("inventory", 8889, (0.74, 0.45)))),
            (dict(t=200.4, cursor=[0.76, 0.46], buttons=[], ctrl=False, context=["inventory"]), _encode_jpg(_make_frame("inventory", 8890, (0.76, 0.46)))),
        ],
    )

    (training / "vision_economy_weights.json").write_text(
        json.dumps({"version": 1, "points_per_exalted": 1000, "points_by_digest": {d_later: 5000}, "total_points": 5000}),
        encoding="utf-8",
    )

    _write_sidecar(
        training,
        {
            d_pos: 2000,
            d_neg: -1000,
            d_nonclick: 1000,
            d_blank: 1000,
            d_synth: 1000,
            d_tuning: 3000,
            d_exam: 3000,
            d_unseen: 4000,
        },
    )

    run2 = uie.run(rec_root, out_dir, device="cpu")
    assert "inv_extra_filters" in run2["splits"]["fit_recordings"]
    econ2 = run2["economy"]
    assert econ2["sidecar_status"] == "valid"
    assert econ2["points_per_exalted"] == 1000
    assert econ2["applied_events"] == 2
    assert econ2["positive_events"] == 1
    assert econ2["negative_events"] == 1
    assert econ2["net_points"] == 1000
    assert econ2["gross_positive_points"] == 2000
    assert econ2["gross_negative_points"] == -1000
    assert econ2["max_abs_points"] == 2000
    assert econ2["net_exalted"] == pytest.approx(1.0)
    assert econ2["rejected_stale"] == 0
    assert econ2["rejected_heldout"] >= 2
    assert econ2["rejected_non_click"] >= 1
    assert econ2["rejected_blank"] >= 1
    assert econ2["rejected_synthetic"] >= 1
    assert econ2["rejected_unseen"] >= 1
    assert econ2["duplicate_skipped"] >= 1
    assert set(econ2["scored_digests"]) == {d_pos, d_neg}
    assert seen_calls[-1]["fit_econ"] == {d_pos: 2000.0, d_neg: -1000.0}
    assert seen_calls[-1]["tuning_has_econ"] is False

    run3 = uie.run(rec_root, out_dir, device="cpu")
    econ3 = run3["economy"]
    assert econ3["applied_events"] == 0
    assert econ3["net_points"] == 0
    assert econ3["rejected_stale"] == 2
    assert set(econ3["scored_digests"]) == {d_pos, d_neg}
    assert seen_calls[-1]["fit_econ"] == {}

    tampered_frame = rec_root / fit_b / "frames" / "00000002.jpg"
    d_tampered_old = rec_digests[fit_b][2]
    tampered_frame.write_bytes(_encode_jpg(_make_frame("inventory", 7777, (0.71, 0.44))))

    _write_sidecar(
        training,
        {
            d_pos: 2000,
            d_neg: -1000,
            d_later: -3000,
            d_tampered_old: 2000,
        },
    )
    run4 = uie.run(training, out_dir, device="cpu")
    econ4 = run4["economy"]
    assert econ4["applied_events"] == 1
    assert econ4["positive_events"] == 0
    assert econ4["negative_events"] == 1
    assert econ4["net_points"] == -3000
    assert econ4["rejected_stale"] == 2
    assert econ4["rejected_unseen"] == 1
    assert set(econ4["scored_digests"]) == {d_pos, d_neg, d_later}
    assert seen_calls[-1]["fit_econ"] == {d_later: -3000.0}
    assert Path(run4["source_root"]).resolve() == rec_root.resolve()


def test_vision_ui_exam_remains_offline_and_decoupled_from_combat():
    module_path = Path(__file__).resolve().parent.parent / "play_runtime" / "vision_ui_exam.py"
    source = module_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {
        "socket", "urllib", "http", "requests", "ctypes", "win32api", "win32gui",
        "pyautogui", "pydirectinput", "keyboard", "mouse",
        "vision_policy", "vision_actions", "vision_session",
        "exalted_rewards", "exalted_confirmations",
    }
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
                imported.add(alias.name.split(".")[-1])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
            imported.add(node.module.split(".")[-1])
            for alias in node.names:
                imported.add(alias.name)
    assert imported.isdisjoint(forbidden), f"Forbidden imports: {imported & forbidden}"
    assert "vision_economy_weights.json" not in source


def test_companions_ui_economy_fingerprint_reruns_on_late_confirmation_and_skips_unchanged(tmp_path, monkeypatch):
    training, _ = _setup_fake_companions_env(tmp_path, monkeypatch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("POE2_COMPANION_DEVICE", raising=False)

    sess = training / "sessions" / "s1"
    sess.mkdir(parents=True)
    (sess / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")
    ui_rec = training / "ui_recordings" / "u1"
    ui_rec.mkdir(parents=True)
    (ui_rec / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")

    calls = []

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        calls.append((script.name, root))
        task_out.mkdir(parents=True, exist_ok=True)
        if script.name == "vision_ui_exam.py":
            (task_out / "summary.json").write_text(
                json.dumps({"tasks": {"panel_recognition": {"supported": True, "accuracy": 0.9, "heldout_samples": 10}}}),
                encoding="utf-8",
            )
        else:
            (task_out / "report.json").write_text(
                json.dumps({"status": "insufficient", "independent_recordings": 1}),
                encoding="utf-8",
            )
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)

    first = companions.run_companions(training, threading.Event(), device="cpu")
    assert first["ui"]["status"] == "ran"
    assert calls[0] == ("vision_ui_exam.py", training / "ui_recordings")

    calls.clear()
    (training / "vision_economy_weights.json").write_text(
        json.dumps({"version": 1, "points_per_exalted": 1000, "points_by_digest": {"a" * 64: 1000}, "total_points": 1000}),
        encoding="utf-8",
    )
    after_combat = companions.run_companions(training, threading.Event(), device="cpu")
    assert calls == []
    assert after_combat["ui"]["status"] == "reused"

    (training / "vision_ui_economy_weights.json").write_text("   ", encoding="utf-8")
    after_blank = companions.run_companions(training, threading.Event(), device="cpu")
    assert calls == []
    assert after_blank["ui"]["status"] == "reused"

    (training / "vision_ui_economy_weights.json").write_text(
        json.dumps({"version": 1, "points_per_exalted": 1000, "points_by_digest": {"a" * 64: 1500}, "total_points": 1500}),
        encoding="utf-8",
    )
    after_invalid = companions.run_companions(training, threading.Event(), device="cpu")
    assert calls == []
    assert after_invalid["ui"]["status"] == "reused"

    sidecar = _write_sidecar(training, {"a" * 64: 2000})
    after_confirm = companions.run_companions(training, threading.Event(), device="cpu")
    assert calls == [("vision_ui_exam.py", training / "ui_recordings")]
    assert after_confirm["ui"]["status"] == "ran"
    assert after_confirm["navigation"]["status"] == "reused"
    assert after_confirm["quest"]["status"] == "reused"

    calls.clear()
    sidecar.write_text(
        json.dumps(
            {"total_points": 2000, "points_by_digest": {"a" * 64: 2000}, "points_per_exalted": 1000, "version": 1},
            indent=2,
        ),
        encoding="utf-8",
    )
    st = sidecar.stat()
    os.utime(sidecar, ns=(st.st_atime_ns + 5_000_000_000, st.st_mtime_ns + 5_000_000_000))
    after_reformat = companions.run_companions(training, threading.Event(), device="cpu")
    assert calls == []
    assert after_reformat["ui"]["status"] == "reused"

    _write_sidecar(training, {"a" * 64: 2000, "b" * 64: -1000})
    after_second = companions.run_companions(training, threading.Event(), device="cpu")
    assert calls == [("vision_ui_exam.py", training / "ui_recordings")]
    assert after_second["ui"]["status"] == "ran"
    assert after_second["navigation"]["status"] == "reused"
    assert after_second["quest"]["status"] == "reused"


def test_companions_does_not_adopt_prior_ui_report_when_new_economy_weights_exist(tmp_path, monkeypatch):
    training, scripts_dir = _setup_fake_companions_env(tmp_path, monkeypatch)
    exp = tmp_path / "Poe2GuideExperiments" / "ui-navigation"
    old_ts = 1_700_000_000.0

    ui_rec_root = training / "ui_recordings"
    for name in ("u1", "u2"):
        d = ui_rec_root / name
        (d / "frames").mkdir(parents=True, exist_ok=True)
        mf = d / "manifest.jsonl"
        mf.write_text('{"t":1}\n', encoding="utf-8")
        os.utime(mf, (old_ts - 100, old_ts - 100))
        os.utime(d / "frames", (old_ts - 100, old_ts - 100))

    ui_out = exp / "ui"
    (ui_out / "frozen_exam").mkdir(parents=True, exist_ok=True)
    ui_model = ui_out / "model.pt"
    ui_model.write_bytes(b"ui-model-bytes")
    ui_sha = hashlib.sha256(b"ui-model-bytes").hexdigest()
    (ui_out / "frozen_exam" / "index.json").write_text(json.dumps({"exam_id": "ui-exam-1"}), encoding="utf-8")

    def write_prior_summary(economy_block=None):
        payload = {
            "version": 1,
            "exam_id": "ui-exam-1",
            "source_root": str(ui_rec_root),
            "model_sha256": ui_sha,
            "splits": {"train_recordings": ["u1"], "exam_recordings": ["u2"]},
            "tasks": {"panel_recognition": {"supported": True, "accuracy": 0.9}},
        }
        if economy_block is not None:
            payload["economy"] = economy_block
        summary_path = ui_out / "summary.json"
        summary_path.write_text(json.dumps(payload), encoding="utf-8")
        os.utime(ui_model, (old_ts, old_ts))
        os.utime(summary_path, (old_ts, old_ts))

    write_prior_summary(None)
    assert companions._can_adopt_existing_report(
        training,
        ui_rec_root,
        companions.COMPANION_TASKS[0],
        ui_out,
        scripts_dir / "vision_ui_exam.py",
    ) == ui_sha

    _write_sidecar(training, {"c" * 64: 1000})
    assert companions._can_adopt_existing_report(
        training,
        ui_rec_root,
        companions.COMPANION_TASKS[0],
        ui_out,
        scripts_dir / "vision_ui_exam.py",
    ) is None

    sidecar_fp, _ = companions._read_ui_economy_sidecar(training)
    assert len(sidecar_fp) == 64

    write_prior_summary({"sidecar_sha256": sidecar_fp, "scored_digests": ["c" * 64]})
    assert companions._can_adopt_existing_report(
        training,
        ui_rec_root,
        companions.COMPANION_TASKS[0],
        ui_out,
        scripts_dir / "vision_ui_exam.py",
    ) == ui_sha

    _write_sidecar(training, {"c" * 64: 1000, "d" * 64: -2000})
    assert companions._can_adopt_existing_report(
        training,
        ui_rec_root,
        companions.COMPANION_TASKS[0],
        ui_out,
        scripts_dir / "vision_ui_exam.py",
    ) is None

    calls = []

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        calls.append((script.name, root))
        if script.name == "vision_ui_exam.py":
            new_fp, _ = companions._read_ui_economy_sidecar(training)
            write_prior_summary({"sidecar_sha256": new_fp, "scored_digests": ["c" * 64, "d" * 64]})
        else:
            task_out.mkdir(parents=True, exist_ok=True)
            (task_out / "report.json").write_text(json.dumps({"status": "insufficient"}), encoding="utf-8")
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)
    res = companions.run_companions(training, threading.Event(), device="cpu")
    assert res["ui"]["status"] == "ran"
    assert ("vision_ui_exam.py", ui_rec_root) in calls

    calls.clear()
    res_again = companions.run_companions(training, threading.Event(), device="cpu")
    assert calls == []
    assert res_again["ui"]["status"] == "reused"


def test_companions_real_ui_root_path_matches_sidecar_resolution(tmp_path):
    training = tmp_path / "Poe2Guide" / "training"
    ui_root = training / "ui_recordings"
    ui_root.mkdir(parents=True)
    expected_sidecar = training / "vision_ui_economy_weights.json"

    assert companions._task_input_root(training, "ui") == ui_root
    assert companions._task_input_root(ui_root, "ui") == ui_root
    assert companions._ui_economy_sidecar_path(training) == expected_sidecar
    assert companions._ui_economy_sidecar_path(ui_root) == expected_sidecar

    if torch is not None and cv2 is not None:
        from play_runtime import vision_ui_exam as uie

        resolved_from_ui = uie._resolve_recordings_root(ui_root)
        resolved_from_training = uie._resolve_recordings_root(training)
        assert resolved_from_ui == ui_root.resolve()
        assert resolved_from_training == ui_root.resolve()
        assert uie._economy_weights_path(ui_root, resolved_from_ui) == expected_sidecar.resolve(strict=False)
        assert uie._economy_weights_path(training, resolved_from_training) == expected_sidecar.resolve(strict=False)
