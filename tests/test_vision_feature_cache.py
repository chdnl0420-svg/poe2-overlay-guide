from contextlib import closing
import hashlib
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from play_runtime import vision_policy as vp


def _make_frame_bytes(seed, shift_x=0, shift_y=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, size=(576, 960, 3), dtype=np.uint8)
    if shift_x or shift_y:
        base = np.roll(base, (shift_y, shift_x), axis=(0, 1))
    ok, buf = cv2.imencode(".jpg", base)
    assert ok
    return buf.tobytes()


def _write_session(folder, frame_specs):
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    digests = []
    lines = []
    for idx, spec in enumerate(frame_specs):
        rel = f"frames/f_{idx:04d}.jpg"
        raw = spec["raw"]
        (folder / rel).write_bytes(raw)
        digests.append(hashlib.sha256(raw).hexdigest())
        row = dict(
            t=spec.get("t", float(idx) * 0.1),
            frame=rel,
            actions=spec.get("actions", ["mouse_right"]),
            segment=spec.get("segment", 1),
        )
        if "cursor" in spec:
            row["cursor"] = spec["cursor"]
        if "reward" in spec:
            row["reward"] = spec["reward"]
        lines.append(json.dumps(row))
    (folder / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf8")
    return digests


class _TinyEncoder(nn.Module):
    def __init__(self, out_dim=12):
        super().__init__()
        self.conv = nn.Conv2d(3, out_dim, kernel_size=3, stride=4, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flat = nn.Flatten()
        self.forward_calls = 0

    def forward(self, x):
        self.forward_calls += 1
        return self.flat(self.pool(self.conv(x)))


def _frozen_tiny_encoder(out_dim=12, seed=7):
    torch.manual_seed(seed)
    net = _TinyEncoder(out_dim=out_dim).eval().requires_grad_(False)
    return net


def test_default_cache_disabled_outside_actual_training_and_for_mocks(tmp_path, monkeypatch):
    fake_local = tmp_path / "localappdata"
    actual_root = fake_local / "Poe2Guide" / "training"
    (actual_root / "sessions").mkdir(parents=True)
    monkeypatch.setenv("LOCALAPPDATA", str(fake_local))

    outside = tmp_path / "fake-training" / "sessions" / "s0"
    _write_session(outside, [dict(raw=_make_frame_bytes(1)), dict(raw=_make_frame_bytes(2))])
    net = _frozen_tiny_encoder()

    vp._extract([outside], net, torch.device("cpu"))
    vp._extract([outside], net, torch.device("cpu"))
    assert net.forward_calls == 2
    assert not (fake_local / "Poe2Guide" / "vision-policy").exists()

    inside = actual_root / "sessions" / "s_mock"
    _write_session(inside, [dict(raw=_make_frame_bytes(3))])

    unfrozen = _TinyEncoder().eval()
    vp._extract([inside], unfrozen, torch.device("cpu"))
    assert not (fake_local / "Poe2Guide" / "vision-policy").exists()

    train_mode = _frozen_tiny_encoder().train()
    vp._extract([inside], train_mode, torch.device("cpu"))
    assert not (fake_local / "Poe2Guide" / "vision-policy").exists()

    monkeypatch.setattr(vp, "_features", lambda n, frames, d: torch.zeros(len(frames), 12))
    vp._extract([inside], _frozen_tiny_encoder(), torch.device("cpu"))
    vp._extract([inside], None, torch.device("cpu"))
    vp._extract([inside], nn.Identity().eval(), torch.device("cpu"))
    assert not (fake_local / "Poe2Guide" / "vision-policy").exists()


def test_default_cache_auto_enabled_only_for_actual_training_and_bounded_wrapper(tmp_path, monkeypatch):
    fake_local = tmp_path / "localappdata"
    actual_root = fake_local / "Poe2Guide" / "training"
    session = actual_root / "sessions" / "s_real"
    exam_session = actual_root / "vision_exam" / "sessions" / "s_real"
    raw0 = _make_frame_bytes(11)
    raw1 = _make_frame_bytes(12)
    _write_session(session, [dict(raw=raw0), dict(raw=raw1)])
    _write_session(exam_session, [dict(raw=raw0), dict(raw=raw1)])
    monkeypatch.setenv("LOCALAPPDATA", str(fake_local))

    net = _frozen_tiny_encoder(out_dim=16, seed=19)
    first = vp._extract([session], net, torch.device("cpu"))
    assert net.forward_calls == 1
    cache_root = fake_local / "Poe2Guide" / "vision-policy" / vp._FEATURE_CACHE_DIRNAME
    assert (cache_root / vp._FEATURE_CACHE_DB).is_file()
    assert not list(actual_root.rglob("*.sqlite*"))

    second = vp._extract([exam_session], net, torch.device("cpu"))
    assert net.forward_calls == 1
    assert torch.equal(first[0][0], second[0][0])

    orig_features = vp._RAW_FEATURES

    def bounded(model, frames, device):
        return orig_features(model, frames, device)

    monkeypatch.setattr(vp, "_features", bounded)
    third = vp._extract([exam_session], net, torch.device("cpu"))
    assert net.forward_calls == 1
    assert torch.equal(first[0][0], third[0][0])


def test_warm_cache_reuses_features_across_runs_with_exact_parity(tmp_path, monkeypatch):
    session = tmp_path / "sessions" / "multi"
    specs = []
    for i in range(10):
        specs.append(dict(
            raw=b"not-a-jpeg" if i == 4 else _make_frame_bytes(100 + i),
            t=float(i) * 0.2,
            actions=["dodge"] if i % 2 else ["move_up", "mouse_right"],
            cursor=[0.25, 0.75],
            segment=1 if i < 6 else 2,
        ))
    _write_session(session, specs)
    net = _frozen_tiny_encoder(out_dim=16, seed=31)

    baseline = vp._extract([session], net, torch.device("cpu"), cache_dir=False)

    cache_dir = tmp_path / "isolated_cache"
    call_sizes = []
    real_features = vp._features

    def spy_features(model, frames, device):
        call_sizes.append(len(frames))
        return real_features(model, frames, device)

    monkeypatch.setattr(vp, "_features", spy_features)

    cold_progress = []
    cold = vp._extract(
        [session], net, torch.device("cpu"),
        on_frames=lambda done, total: cold_progress.append((done, total)),
        cache_dir=cache_dir,
    )
    assert sum(call_sizes) == 9
    call_sizes.clear()

    warm_progress = []
    warm = vp._extract(
        [session], net, torch.device("cpu"),
        on_frames=lambda done, total: warm_progress.append((done, total)),
        cache_dir=cache_dir,
    )
    assert call_sizes == []
    assert cold_progress == warm_progress
    assert len(baseline) == len(cold) == len(warm) == 2
    for (bf, bl, bc), (cf, cl, cc), (wf, wl, wc) in zip(baseline, cold, warm):
        assert torch.equal(bf, cf)
        assert torch.equal(cf, wf)
        assert list(bl) == list(cl) == list(wl)
        assert bl.timestamps == cl.timestamps == wl.timestamps
        assert bl.batch == cl.batch == wl.batch
        assert torch.equal(bc, cc)
        assert torch.equal(cc, wc)


def test_cache_keys_on_encoder_weights_preproc_revision_and_image_bytes(tmp_path, monkeypatch):
    session = tmp_path / "sessions" / "keys"
    raw_a = _make_frame_bytes(201)
    raw_b = _make_frame_bytes(202)
    _write_session(session, [dict(raw=raw_a), dict(raw=raw_b)])
    cache_dir = tmp_path / "cache"
    net = _frozen_tiny_encoder(out_dim=12, seed=41)

    call_sizes = []
    real_features = vp._features

    def spy_features(model, frames, device):
        call_sizes.append(len(frames))
        return real_features(model, frames, device)

    monkeypatch.setattr(vp, "_features", spy_features)

    out_initial = vp._extract([session], net, torch.device("cpu"), cache_dir=cache_dir)
    assert call_sizes == [2]
    call_sizes.clear()

    with torch.no_grad():
        net.conv.bias[0] += 0.5
    out_mutated = vp._extract([session], net, torch.device("cpu"), cache_dir=cache_dir)
    assert call_sizes == [2]
    assert not torch.equal(out_initial[0][0][:, :12], out_mutated[0][0][:, :12])
    call_sizes.clear()

    monkeypatch.setattr(vp, "_FEATURE_CACHE_PREPROC_REV", vp._FEATURE_CACHE_PREPROC_REV + ":v2")
    vp._extract([session], net, torch.device("cpu"), cache_dir=cache_dir)
    assert call_sizes == [2]
    call_sizes.clear()

    raw_b_changed = _make_frame_bytes(203)
    (session / "frames" / "f_0001.jpg").write_bytes(raw_b_changed)
    out_partial = vp._extract([session], net, torch.device("cpu"), cache_dir=cache_dir)
    assert call_sizes == [1]
    expected = vp._extract([session], net, torch.device("cpu"), cache_dir=False)
    assert torch.equal(out_partial[0][0], expected[0][0])


def test_fresh_temporal_flow_preserved_on_cache_hit(tmp_path, monkeypatch):
    raw_a1 = _make_frame_bytes(301)
    raw_a2 = _make_frame_bytes(302)
    raw_b = _make_frame_bytes(301, shift_x=-8, shift_y=4)

    s1 = tmp_path / "sessions" / "s1"
    s2 = tmp_path / "sessions" / "s2"
    _write_session(s1, [dict(raw=raw_a1, t=0.0), dict(raw=raw_b, t=0.1)])
    _write_session(s2, [dict(raw=raw_a2, t=0.0), dict(raw=raw_b, t=0.1)])

    net = _frozen_tiny_encoder(out_dim=12, seed=55)
    cache_dir = tmp_path / "cache"

    call_sizes = []
    real_features = vp._features

    def spy_features(model, frames, device):
        call_sizes.append(len(frames))
        return real_features(model, frames, device)

    monkeypatch.setattr(vp, "_features", spy_features)

    out1 = vp._extract([s1], net, torch.device("cpu"), cache_dir=cache_dir)
    assert call_sizes == [2]
    call_sizes.clear()

    out2 = vp._extract([s2], net, torch.device("cpu"), cache_dir=cache_dir)
    assert call_sizes == [1]

    expected2 = vp._extract([s2], net, torch.device("cpu"), cache_dir=False)
    assert torch.equal(out1[0][0][1, :12], out2[0][0][1, :12])
    assert not torch.equal(out1[0][0][1, 12:], out2[0][0][1, 12:])
    assert torch.equal(out2[0][0], expected2[0][0])


def test_preserves_weights_labels_dedupe_excluded_and_seen(tmp_path):
    raw_0 = _make_frame_bytes(401)
    raw_1 = _make_frame_bytes(402)
    raw_2 = _make_frame_bytes(403)
    session = tmp_path / "sessions" / "flags"
    digests = _write_session(session, [
        dict(raw=raw_0, t=0.0, actions=["dodge"], cursor=[0.1, 0.2]),
        dict(raw=raw_1, t=0.1, actions=["mouse_right"], cursor=[0.3, 0.4]),
        dict(raw=raw_0, t=0.2, actions=["move_up"], cursor=[0.5, 0.6]),
        dict(raw=raw_2, t=0.3, actions=["dodge"], cursor=[0.7, 0.8]),
    ])
    excluded = {digests[1]}
    weights = {digests[0]: 2.5, digests[3]: 4.0}
    net = _frozen_tiny_encoder(out_dim=12, seed=61)
    cache_dir = tmp_path / "cache"

    for dedupe in (False, True):
        seen_uncached = set()
        expected = vp._extract(
            [session], net, torch.device("cpu"),
            excluded=excluded, weights=weights, seen=seen_uncached,
            deduplicate=dedupe, cache_dir=False,
        )
        seen_cold = set()
        cold = vp._extract(
            [session], net, torch.device("cpu"),
            excluded=excluded, weights=weights, seen=seen_cold,
            deduplicate=dedupe, cache_dir=cache_dir,
        )
        seen_warm = set()
        warm = vp._extract(
            [session], net, torch.device("cpu"),
            excluded=excluded, weights=weights, seen=seen_warm,
            deduplicate=dedupe, cache_dir=cache_dir,
        )
        assert seen_uncached == seen_cold == seen_warm
        assert digests[1] not in seen_warm
        assert torch.equal(expected[0][0], cold[0][0])
        assert torch.equal(expected[0][0], warm[0][0])
        assert expected[0][1].weights == cold[0][1].weights == warm[0][1].weights
        assert expected[0][1].timestamps == cold[0][1].timestamps == warm[0][1].timestamps
        assert list(expected[0][1]) == list(cold[0][1]) == list(warm[0][1])


def test_corrupt_entries_and_corrupt_db_ignored_and_repaired(tmp_path, monkeypatch):
    session = tmp_path / "sessions" / "corrupt"
    digests = _write_session(session, [
        dict(raw=_make_frame_bytes(501)),
        dict(raw=_make_frame_bytes(502)),
        dict(raw=_make_frame_bytes(503)),
    ])
    net = _frozen_tiny_encoder(out_dim=12, seed=71)
    cache_dir = tmp_path / "cache"

    expected = vp._extract([session], net, torch.device("cpu"), cache_dir=cache_dir)
    db_path = cache_dir / vp._FEATURE_CACHE_DB
    ns_key = vp._encoder_cache_key(net, torch.device("cpu"), require_frozen=False)

    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute(
            "UPDATE entries SET vec = ? WHERE ns = ? AND digest = ?",
            (b"short", ns_key, digests[0]),
        )
        nan_vec = np.full(12, np.nan, dtype="<f4").tobytes()
        nan_chk = vp._entry_checksum(ns_key, digests[1], 12, nan_vec)
        conn.execute(
            "UPDATE entries SET vec = ?, checksum = ? WHERE ns = ? AND digest = ?",
            (nan_vec, nan_chk, ns_key, digests[1]),
        )
        conn.commit()

    call_sizes = []
    real_features = vp._features

    def spy_features(model, frames, device):
        call_sizes.append(len(frames))
        return real_features(model, frames, device)

    monkeypatch.setattr(vp, "_features", spy_features)

    repaired = vp._extract([session], net, torch.device("cpu"), cache_dir=cache_dir)
    assert call_sizes == [2]
    assert torch.equal(expected[0][0], repaired[0][0])

    call_sizes.clear()
    after_repair = vp._extract([session], net, torch.device("cpu"), cache_dir=cache_dir)
    assert call_sizes == []
    assert torch.equal(expected[0][0], after_repair[0][0])

    db_path.write_bytes(b"corrupted-not-a-sqlite-database-header-12345")
    recovered = vp._extract([session], net, torch.device("cpu"), cache_dir=cache_dir)
    assert call_sizes == [3]
    assert torch.equal(expected[0][0], recovered[0][0])

    call_sizes.clear()
    after_recover = vp._extract([session], net, torch.device("cpu"), cache_dir=cache_dir)
    assert call_sizes == []
    assert torch.equal(expected[0][0], after_recover[0][0])


def test_bounded_lru_eviction_and_single_file_storage(tmp_path, monkeypatch):
    frames = [_make_frame_bytes(600 + i) for i in range(6)]
    s_first = tmp_path / "sessions" / "first"
    s_touch = tmp_path / "sessions" / "touch"
    s_more = tmp_path / "sessions" / "more"
    d_first = _write_session(s_first, [dict(raw=frames[i]) for i in range(4)])
    _write_session(s_touch, [dict(raw=frames[0]), dict(raw=frames[1])])
    d_more = _write_session(s_more, [dict(raw=frames[4]), dict(raw=frames[5])])

    net = _frozen_tiny_encoder(out_dim=12, seed=81)
    cache_dir = tmp_path / "bounded_cache"
    store = vp._FeatureCache(cache_dir, max_entries=4, max_bytes=4 * 12 * 4)
    try:
        vp._extract([s_first], net, torch.device("cpu"), cache_dir=store)
        vp._extract([s_touch], net, torch.device("cpu"), cache_dir=store)
        vp._extract([s_more], net, torch.device("cpu"), cache_dir=store)
    finally:
        store.close()

    files = [p.name for p in cache_dir.iterdir()]
    assert files == [vp._FEATURE_CACHE_DB]

    with closing(sqlite3.connect(str(cache_dir / vp._FEATURE_CACHE_DB))) as conn:
        rows = conn.execute("SELECT digest, dim, vec FROM entries").fetchall()
    assert len(rows) == 4
    kept = {r[0] for r in rows}
    assert kept == {d_first[0], d_first[1], d_more[0], d_more[1]}
    for _, dim, blob in rows:
        assert dim == 12
        assert len(blob) == 12 * 4
        assert not blob.startswith(b"\x80")


def test_cuda_oom_fallback_uses_cpu_namespace(tmp_path, monkeypatch):
    session = tmp_path / "sessions" / "oom"
    _write_session(session, [dict(raw=_make_frame_bytes(701)), dict(raw=_make_frame_bytes(702))])
    net = _frozen_tiny_encoder(out_dim=12, seed=91)
    cache_dir = tmp_path / "oom_cache"

    real_features = vp._features
    attempts = []

    def oom_on_cuda(model, frames, device):
        attempts.append(torch.device(device).type)
        if torch.device(device).type == "cuda":
            raise torch.cuda.OutOfMemoryError("simulated oom")
        return real_features(model, frames, device)

    monkeypatch.setattr(vp, "_features", oom_on_cuda)

    out_oom = vp._extract([session], net, torch.device("cuda"), cache_dir=cache_dir)
    assert attempts == ["cuda", "cpu"]
    attempts.clear()

    out_cpu = vp._extract([session], net, torch.device("cpu"), cache_dir=cache_dir)
    assert attempts == []
    assert torch.equal(out_oom[0][0], out_cpu[0][0])


def test_real_mobilenet_encoder_and_exam_deepcopy_share_cache_key(tmp_path, monkeypatch):
    from copy import deepcopy

    session = tmp_path / "sessions" / "mobilenet"
    _write_session(session, [dict(raw=_make_frame_bytes(801)), dict(raw=_make_frame_bytes(802))])
    torch.manual_seed(123)
    net = vp._encoder(False)
    exam_clone = deepcopy(net).cpu().float().eval()

    key_train = vp._encoder_cache_key(net, torch.device("cpu"), require_frozen=True)
    key_exam = vp._encoder_cache_key(exam_clone, torch.device("cpu"), require_frozen=True)
    assert key_train is not None and key_train == key_exam

    cache_dir = tmp_path / "mobilenet_cache"
    call_sizes = []
    real_features = vp._features

    def spy_features(model, frames, device):
        call_sizes.append(len(frames))
        return real_features(model, frames, device)

    monkeypatch.setattr(vp, "_features", spy_features)

    first = vp._extract([session], net, torch.device("cpu"), cache_dir=cache_dir)
    assert call_sizes == [2]
    assert first[0][0].shape == (2, vp.DIM + vp._FLOW)
    call_sizes.clear()

    second = vp._extract([session], exam_clone, torch.device("cpu"), cache_dir=cache_dir)
    assert call_sizes == []
    assert torch.equal(first[0][0], second[0][0])


def test_locked_db_does_not_delete_valid_cache_file(tmp_path, monkeypatch):
    session = tmp_path / "sessions" / "locked"
    _write_session(session, [dict(raw=_make_frame_bytes(901))])
    net = _frozen_tiny_encoder(out_dim=12, seed=97)
    cache_dir = tmp_path / "locked_cache"

    first = vp._extract([session], net, torch.device("cpu"), cache_dir=cache_dir)
    db_path = cache_dir / vp._FEATURE_CACHE_DB
    assert db_path.is_file()
    before_bytes = db_path.read_bytes()

    def raise_locked(self):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(vp._FeatureCache, "_connect_fresh", raise_locked)
    second = vp._extract([session], net, torch.device("cpu"), cache_dir=cache_dir)
    assert torch.equal(first[0][0], second[0][0])
    assert db_path.is_file()
    assert db_path.read_bytes() == before_bytes

