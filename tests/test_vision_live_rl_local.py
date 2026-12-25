import hashlib
import json
import threading
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from play_runtime import vision_live_training as vlt
from play_runtime import vision_local_judge as vlj


def _make_frame(bar_width=140, mana_fill=0.8, playfield_val=40):
    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    # Playfield
    frame[96:448, 448:704] = playfield_val
    # Enemy HP bar in [0:81, 269:691] (aligned to 8px JPEG blocks to prevent ringing shift)
    if bar_width > 0:
        frame[32:40, 269 + 48 : 269 + 48 + bar_width] = (0, 0, 240)
        frame[16:24, 269 + 112 : 269 + 152] = (255, 255, 255)
    if mana_fill > 0:
        h = int((549 - 494) * mana_fill)
        frame[549 - h : 549, 869:922] = (220, 120, 20)
    return frame


def _write_pending_batch(root: Path, batch_name: str, pairs: list[tuple[dict, np.ndarray, np.ndarray]]):
    folder = root / "vision_pending" / batch_name
    frames_dir = folder / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    lines = []
    for idx, (row, before, after) in enumerate(pairs):
        f_name = f"frame_{idx:08d}.jpg"
        a_name = f"after_{idx:08d}.jpg"
        ok1, b1 = cv2.imencode(".jpg", before)
        ok2, b2 = cv2.imencode(".jpg", after)
        assert ok1 and ok2
        (frames_dir / f_name).write_bytes(b1.tobytes())
        (frames_dir / a_name).write_bytes(b2.tobytes())
        hashes[f_name] = hashlib.sha256(b1.tobytes()).hexdigest()
        hashes[a_name] = hashlib.sha256(b2.tobytes()).hexdigest()
        entry = dict(row, frame=f"frames/{f_name}", after=f"frames/{a_name}")
        lines.append(json.dumps(entry))
    (folder / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf8")
    (folder / "closed.flag").write_text(json.dumps(hashes), encoding="utf8")
    return folder


def test_local_judge_offense_hit_mana_drop_idle_and_uncertain(tmp_path):
    root = tmp_path / "training"
    root.mkdir()
    (root / "vision_auto.enabled").write_text("", encoding="utf8")

    # 1) Attack reduces enemy HP bar -> positive reward
    b1 = _make_frame(bar_width=140, mana_fill=0.8)
    a1 = _make_frame(bar_width=100, mana_fill=0.8)
    r1 = dict(segment=0, t=1.0, actions=["attack"], cursor=[0.5, 0.5])

    b2 = _make_frame(bar_width=100, mana_fill=0.8)
    a2 = _make_frame(bar_width=100, mana_fill=0.4)
    r2 = dict(segment=0, t=5.0, actions=["dodge"], cursor=[0.5, 0.5])

    b3 = _make_frame(bar_width=100, mana_fill=0.8)
    a3 = _make_frame(bar_width=100, mana_fill=0.4)
    r3 = dict(segment=0, t=10.0, actions=[], cursor=None, opportunity="idle_evade")

    # 4) Ambiguous attack (no HP drop) -> uncertain (not published)
    b4 = _make_frame(bar_width=100, mana_fill=0.8)
    a4 = _make_frame(bar_width=100, mana_fill=0.8)
    r4 = dict(segment=0, t=15.0, actions=["attack"], cursor=[0.5, 0.5])

    for row in (r2, r3):
        result = vlj.judge_pair_local(b2, a2, row, {})
        assert result["outcome"] == "unknown"
        assert result["reward"] is None

    death = b2.copy()
    death[:16, :16] = 255
    _write_pending_batch(root, "a" * 32, [(r1, b1, a1), (r2, b2, a2), (r3, b3, a3), (r4, b4, a4),
        (dict(r2, t=20.0), b2, death), (dict(r3, t=25.0), b3, death)])

    cancel = threading.Event()
    with patch.object(vlj, "_death_detected", side_effect=lambda frame: bool(frame[4, 4, 0] > 240)):
        counts = vlj.judge_pending_local(root, cancel)
    assert counts["judged"] == 6
    assert counts["accepted"] == 3
    assert counts["uncertain"] == 3
    assert counts["failed"] == 0

    manifest = root / "vision_feedback" / ("local_" + "a" * 32) / "manifest.jsonl"
    assert manifest.is_file()
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf8").splitlines() if line.strip()]
    assert len(rows) == 3
    assert rows[0]["reward"] > 0
    assert rows[1]["reward"] < 0
    assert rows[2]["actions"] == ["idle_evade"]
    assert rows[2]["reward"] < 0


def test_policy_folders_reads_local_and_feedback_only_uses_l2sp_and_short_epochs(tmp_path):
    torch = pytest.importorskip("torch")
    from play_runtime import vision_policy as vp

    fb_dir = tmp_path / "vision_feedback" / "local_batch1"
    fb_dir.mkdir(parents=True)
    (fb_dir / "manifest.jsonl").write_text("{}\n", encoding="utf8")
    folders = vp._folders(tmp_path, "vision_feedback")
    assert [p.name for p in folders] == ["local_batch1"]

    torch.manual_seed(0)
    keys = ["dodge", "mouse_right", "move_up"]
    base_model = vp._MotionHead(keys)
    x = torch.randn(4, 32, vp.DIM + vp._FLOW)
    chosen = torch.zeros(4, 32, len(keys))
    chosen[:, :, 0] = 1.0
    rewards = torch.ones(4, 32)
    aux = vp._AuxiliaryBatch(x, chosen, rewards, torch.zeros(4, 32, dtype=torch.bool))

    seen_epochs = []
    # Without L2-SP vs with strong L2-SP
    m_free = vp._MotionHead(keys)
    m_free.load_state_dict(base_model.state_dict())
    vp._fit([], keys, m_free, aux, on_epoch=seen_epochs.append, l2_sp_weight=0.0)
    assert seen_epochs == [1, 2, 3, 4, 5]

    m_reg = vp._MotionHead(keys)
    m_reg.load_state_dict(base_model.state_dict())
    vp._fit([], keys, m_reg, aux, l2_sp_weight=10.0)

    def drift(m):
        return sum(
            float((p - b).pow(2).sum().item())
            for p, b in zip(m.parameters(), base_model.parameters())
        )

    assert drift(m_reg) < drift(m_free)


def test_live_trainer_runs_local_judge_and_training_without_api_consent(tmp_path):
    root = tmp_path / "training"
    root.mkdir()
    (root / "vision_auto.enabled").write_text("", encoding="utf8")
    # Note: vision_judge.enabled is intentionally NOT created (no paid API consent).

    policy_dir = tmp_path / "vision-policy"
    policy_dir.mkdir()
    (policy_dir / "candidate.pt").write_bytes(b"model")
    (policy_dir / "metrics.json").write_text("{}", encoding="utf8")

    b1 = _make_frame(bar_width=140, mana_fill=0.8)
    a1 = _make_frame(bar_width=100, mana_fill=0.8)
    r1 = dict(segment=0, t=1.0, actions=["attack"], cursor=[0.5, 0.5])
    _write_pending_batch(root, "b" * 32, [(r1, b1, a1)])

    trained = []

    class FakeBridge:
        _train_lock = threading.Lock()

        @staticmethod
        def available():
            return True

        @staticmethod
        def train_vision(r, cancel, status, **kwargs):
            trained.append(r)
            return "화면 학습 완료 · 별도 세션 검증 통과"

    cancel = threading.Event()
    with patch.object(vlt, "_bridge", return_value=FakeBridge):
        trainer = vlt.LiveTrainer(root, cancel, interval=10.0, min_samples=1)
        try:
            trainer._step()
        finally:
            trainer.finish()

    assert trainer.stats["local_judge_calls"] == 1
    assert trainer.stats["judge_calls"] == 0
    assert len(trained) == 1
    assert trainer.stats["published"] == 1


def test_live_trainer_falls_back_to_local_judge_when_api_judge_returns_zero(tmp_path):
    root = tmp_path / "training"
    root.mkdir()
    (root / "vision_auto.enabled").write_text("", encoding="utf8")
    (root / "vision_judge.enabled").write_text("", encoding="utf8")

    policy_dir = tmp_path / "vision-policy"
    policy_dir.mkdir()
    (policy_dir / "candidate.pt").write_bytes(b"model")
    (policy_dir / "metrics.json").write_text("{}", encoding="utf8")

    b1 = _make_frame(bar_width=140, mana_fill=0.8)
    a1 = _make_frame(bar_width=100, mana_fill=0.8)
    r1 = dict(segment=0, t=1.0, actions=["attack"], cursor=[0.5, 0.5])
    _write_pending_batch(root, "c" * 32, [(r1, b1, a1)])

    class FakeApiJudge:
        @staticmethod
        def judge_pending(r, cancel, status):
            # Simulates no_key / API failure with 0 judged & 0 accepted
            return dict(judged=0, accepted=0, unknown=0, failed=1, pending=1)

    trained = []

    class FakeBridge:
        _train_lock = threading.Lock()

        @staticmethod
        def available():
            return True

        @staticmethod
        def train_vision(r, cancel, status, **kwargs):
            trained.append(r)
            return "화면 학습 완료 · 별도 세션 검증 통과"

    cancel = threading.Event()
    with patch.object(vlt, "_judge", return_value=FakeApiJudge), patch.object(
        vlt, "_bridge", return_value=FakeBridge
    ):
        trainer = vlt.LiveTrainer(root, cancel, interval=10.0, min_samples=1)
        try:
            trainer._step()
        finally:
            trainer.finish()

    assert trainer.stats["judge_calls"] == 1
    assert trainer.stats["local_judge_fallback_calls"] == 1
    assert trainer.stats["local_judge_calls"] == 1
    assert len(trained) == 1
    assert (root / "vision_feedback" / ("local_" + "c" * 32) / "manifest.jsonl").is_file()


def test_extract_bounds_recovery_walk_emits_walk_only_without_mouse_click():
    from play_runtime import vision_actions as va

    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    shot = {"client": (0, 0, 960, 576)}
    bindings = {
        1: "mouse_left",
        ord("W"): "move_up",
        ord("S"): "move_down",
        ord("A"): "move_left",
        ord("D"): "move_right",
    }
    # Cursor in protected right-hand inventory zone (u=0.85 >= 0.62) -> normally blocked by cursor_bounds
    pred = {"keys": ["mouse_left"], "cursor": [0.85, 0.30], "confidence": 0.92}
    assert va.drop_reason(pred, shot, frame, bindings) == "cursor_bounds"

    rec = va.extract_bounds_recovery_walk(pred, shot, frame, bindings)
    assert rec is not None
    assert "mouse_left" not in rec["keys"]
    assert va.is_walk_only(rec["keys"])
    assert "move_right" in rec["keys"]
    assert "move_up" in rec["keys"]
    assert va.drop_reason(rec, shot, frame, bindings) == ""

