import json
import math
import sys
import threading
import types
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from play_runtime import vision_judge as judge
from play_runtime.vision_feedback import Feedback


def _valid_frame(value=120):
    frame = np.full((576, 960, 3), value, np.uint8)
    frame[240:, :448] = 0
    frame[494:549, 869:922] = (240, 10, 10)
    frame[-20::2, 448:652] = 255
    return frame


def _setup_markers(root):
    for marker in ("vision_auto.enabled", "vision_judge.enabled"):
        (root / marker).touch()


def _write_pending_batch(root, rows, batch_name="opp", values=None):
    folder = root / "vision_pending" / batch_name
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    _setup_markers(root)
    (folder / "closed.flag").touch()
    out = []
    for idx, spec in enumerate(rows):
        v0, v1 = values[idx] if values else (80 + idx * 10, 95 + idx * 10)
        before_rel = f"frames/frame_{idx:08d}.jpg"
        after_rel = f"frames/after_{idx:08d}.jpg"
        (folder / before_rel).write_bytes(cv2.imencode(".jpg", _valid_frame(v0))[1].tobytes())
        (folder / after_rel).write_bytes(cv2.imencode(".jpg", _valid_frame(v1))[1].tobytes())
        row = dict(frame=before_rel, after=after_rel, segment=1, t=float(idx + 1))
        row.update(spec)
        out.append(json.dumps(row))
    (folder / "manifest.jsonl").write_text("\n".join(out) + "\n", encoding="utf8")
    return folder


def _install_mock_guard(monkeypatch, fn):
    mod = types.ModuleType("play_runtime.vision_reward_guard")
    mod.guarded_reward = fn
    monkeypatch.setitem(sys.modules, "play_runtime.vision_reward_guard", mod)
    return mod


def test_offer_opportunity_captures_masked_pairs_for_all_kinds(tmp_path):
    _setup_markers(tmp_path)
    before = np.full((576, 960, 3), 180, np.uint8)
    after = np.full((576, 960, 3), 90, np.uint8)
    with patch("play_runtime.demo_recording._check_screen"):
        writer = Feedback(tmp_path, Mock())
        writer.opportunity_cooldown = 1.0
        for idx, kind in enumerate(("idle_attack", "idle_evade", "idle_move")):
            t0 = 1.0 + idx * 2.0
            writer.offer(before, t0)
            assert writer.offer_opportunity(before, t0, kind) is True
            writer.offer(after, t0 + 0.3)
        writer.close()

    manifest, = tmp_path.glob("vision_pending/*/manifest.jsonl")
    assert (manifest.parent / "closed.flag").exists()
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf8").splitlines()]
    assert [r["opportunity"] for r in rows] == ["idle_attack", "idle_evade", "idle_move"]
    for row in rows:
        assert set(row) == {"frame", "after", "segment", "t", "actions", "cursor", "opportunity"}
        assert row["actions"] == []
        assert row["cursor"] is None
        for key, expected_val in (("frame", 180), ("after", 90)):
            data = (manifest.parent / row[key]).read_bytes()
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            assert not img[240:, :448].any()
            assert abs(int(img[100, 500, 0]) - expected_val) <= 2
    assert (before == 180).all()


def test_offer_opportunity_requires_active_markers_and_panel_protection(tmp_path):
    frame = np.full((576, 960, 3), 140, np.uint8)
    for only_flag in (None, "vision_auto.enabled", "vision_judge.enabled"):
        sub = tmp_path / f"flag_{only_flag}"
        sub.mkdir()
        if only_flag:
            (sub / only_flag).touch()
        with patch("play_runtime.demo_recording._check_screen"):
            writer = Feedback(sub, Mock())
            local = only_flag == "vision_auto.enabled"
            assert writer.offer_opportunity(frame, 1.0, "idle_attack") is local
            writer.offer(frame // 2, 1.3)
            writer.close()
        assert bool(list(sub.rglob("*.jpg"))) is local
        with patch.object(judge, "_request") as request:
            assert not judge.judge_pending(sub, threading.Event(), lambda _: None)["judged"]
            request.assert_not_called()

    panel_dir = tmp_path / "panel_block"
    panel_dir.mkdir()
    _setup_markers(panel_dir)
    with patch("play_runtime.demo_recording._check_screen", side_effect=[None, ValueError("unsafe_screen")]):
        writer = Feedback(panel_dir, Mock())
        assert writer.offer_opportunity(frame, 1.0, "idle_evade") is True
        writer.offer(frame // 2, 1.3)
        writer.close()
    assert not list(panel_dir.rglob("*.jpg"))


def test_offer_opportunity_budget_cooldown_and_rejections(tmp_path):
    _setup_markers(tmp_path)
    frame = np.full((576, 960, 3), 160, np.uint8)
    after = np.full((576, 960, 3), 80, np.uint8)
    with patch("play_runtime.demo_recording._check_screen"):
        writer = Feedback(tmp_path, Mock())
        writer.opportunity_budget = 2
        writer.opportunity_cooldown = 2.0

        for bad_kind in ("", None, "attack", "move_up", "idle_noop", "noop", 123):
            assert writer.offer_opportunity(frame, 1.0, bad_kind) is False
        for bad_t in (-1.0, math.nan, math.inf, True, "1.0"):
            assert writer.offer_opportunity(frame, bad_t, "idle_attack") is False
        assert writer.offer_opportunity(np.zeros((10, 10, 3), np.uint8), 1.0, "idle_attack") is False

        assert writer.offer_opportunity(frame, 1.0, "idle_attack") is True
        assert writer.offer_opportunity(frame, 1.5, "idle_evade") is False
        writer.offer(after, 1.3)

        assert writer.offer_opportunity(frame, 3.0, "idle_evade") is True
        writer.offer(after, 3.3)

        assert writer.offer_opportunity(frame, 6.0, "idle_move") is False
        writer.offer(after, 6.3)

        writer.offer(frame, 8.0, 8.1, ["idle_attack"], None)
        writer.offer(after, 8.3)
        writer.offer(frame, 9.0, 9.1, ["noop"], None)
        writer.offer(after, 9.3)
        writer.close()

    manifest, = tmp_path.glob("vision_pending/*/manifest.jsonl")
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf8").splitlines()]
    assert [r["opportunity"] for r in rows] == ["idle_attack", "idle_evade"]


def test_offer_opportunity_cancelled_by_intervening_action(tmp_path):
    _setup_markers(tmp_path)
    frame = np.full((576, 960, 3), 170, np.uint8)
    after = np.full((576, 960, 3), 70, np.uint8)
    with patch("play_runtime.demo_recording._check_screen"):
        writer = Feedback(tmp_path, Mock())
        assert writer.offer_opportunity(frame, 1.0, "idle_attack") is True
        writer.offer(frame, 1.1, 1.15, ["move_up"], None)
        writer.offer(after, 1.45)
        writer.close()

    manifest, = tmp_path.glob("vision_pending/*/manifest.jsonl")
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf8").splitlines()]
    assert len(rows) == 1
    assert "opportunity" not in rows[0]
    assert rows[0]["actions"] == ["move_up"]


def test_judge_opportunity_negative_only_and_no_synthetic_buttons(tmp_path, monkeypatch):
    _write_pending_batch(
        tmp_path,
        [
            dict(actions=[], cursor=None, opportunity="idle_attack"),
            dict(actions=[], cursor=None, opportunity="idle_evade"),
            dict(actions=[], cursor=None, opportunity="idle_move"),
            dict(actions=[], cursor=None, opportunity="idle_evade"),
        ],
    )
    calls = []

    def fake_guard(state, **kwargs):
        calls.append(dict(kwargs))
        state["calls"] = state.get("calls", 0) + 1
        if kwargs["outcome"] == "failure":
            return -kwargs["strength"] / 3
        return None

    _install_mock_guard(monkeypatch, fake_guard)

    with patch.object(judge.boss_review, "api_key", return_value="mock"), \
            patch.object(judge, "_panel", return_value=False), \
            patch.object(judge, "_request", side_effect=[
                ("failure", 2, "none"),
                ("success", 3, "none"),
                ("failure", 1, "walk"),
                ("failure", 3, "none"),
            ]):
        res = judge.judge_pending(tmp_path, threading.Event(), lambda _: None)

    assert res == dict(judged=4, accepted=2, unknown=2, failed=0, pending=0)
    saved = tmp_path / "vision_feedback" / "api_opp" / "manifest.jsonl"
    records = [json.loads(line) for line in saved.read_text(encoding="utf8").splitlines()]
    assert len(records) == 2
    assert records[0]["actions"] == ["idle_attack"]
    assert records[0]["cursor"] is None
    assert records[0]["reward"] == pytest.approx(-2 / 3)
    assert "evasion" not in records[0]
    assert records[1]["actions"] == ["idle_evade"]
    assert records[1]["cursor"] is None
    assert records[1]["reward"] == pytest.approx(-1.0)
    assert "evasion" not in records[1]

    assert [c["category"] for c in calls] == ["idle_attack", "idle_evade", "idle_move", "idle_evade"]
    assert [c["outcome"] for c in calls] == ["failure", "unknown", "unknown", "failure"]
    ledger = json.loads((tmp_path / "vision_judge.json").read_text(encoding="utf8"))
    assert ledger["reward_guard"]["calls"] == 4


def test_judge_rejects_malformed_unknown_noop_and_faked_keys(tmp_path, monkeypatch):
    _write_pending_batch(
        tmp_path,
        [
            dict(actions=[], cursor=None),
            dict(actions=["idle_attack"], cursor=None),
            dict(actions=["noop"], cursor=None),
            dict(actions=[], cursor=None, opportunity="idle_unknown"),
            dict(actions=["move_up"], cursor=None, opportunity="idle_move"),
            dict(actions=[], cursor=[0.5, 0.5], opportunity="idle_attack"),
            dict(actions=[], cursor=None, opportunity="idle_attack", right_slot=1),
        ],
    )
    _install_mock_guard(monkeypatch, Mock(return_value=-1.0))
    statuses = []
    with patch.object(judge.boss_review, "api_key", return_value="mock"), \
            patch.object(judge, "_panel", return_value=False), \
            patch.object(judge, "_request") as req:
        res = judge.judge_pending(tmp_path, threading.Event(), statuses.append)

    req.assert_not_called()
    assert res == dict(judged=0, accepted=0, unknown=0, failed=7, pending=0)
    ledger = json.loads((tmp_path / "vision_judge.json").read_text(encoding="utf8"))
    assert ledger["diagnostics"]["local_validation"] == 7
    assert ledger["diagnostics"]["api_errors"] == 0


def test_judge_reward_guard_none_becomes_unknown_and_persists_state(tmp_path, monkeypatch):
    _write_pending_batch(
        tmp_path,
        [
            dict(actions=[], cursor=None, opportunity="idle_attack"),
            dict(actions=[], cursor=None, opportunity="idle_move"),
        ],
    )
    seen_kwargs = []

    def stateful_guard(state, *, category, outcome, strength, t, before_bar, after_bar, evasion):
        seen_kwargs.append(
            dict(
                category=category,
                outcome=outcome,
                strength=strength,
                t=t,
                before_bar=before_bar,
                after_bar=after_bar,
                evasion=evasion,
            )
        )
        history = state.setdefault("seen_categories", [])
        history.append(category)
        return None if category == "idle_attack" else -0.5

    _install_mock_guard(monkeypatch, stateful_guard)
    with patch.object(judge.boss_review, "api_key", return_value="mock"), \
            patch.object(judge, "_panel", return_value=False), \
            patch.object(judge, "_request", side_effect=[("failure", 2, "none"), ("failure", 2, "none")]):
        res = judge.judge_pending(tmp_path, threading.Event(), lambda _: None)

    assert res == dict(judged=2, accepted=1, unknown=1, failed=0, pending=0)
    assert seen_kwargs[0] == dict(
        category="idle_attack",
        outcome="failure",
        strength=2,
        t=1.0,
        before_bar=None,
        after_bar=None,
        evasion=None,
    )
    ledger = json.loads((tmp_path / "vision_judge.json").read_text(encoding="utf8"))
    assert ledger["reward_guard"]["seen_categories"] == ["idle_attack", "idle_move"]
    saved = tmp_path / "vision_feedback" / "api_opp" / "manifest.jsonl"
    records = [json.loads(line) for line in saved.read_text(encoding="utf8").splitlines()]
    assert [r["actions"] for r in records] == [["idle_move"]]
    assert records[0]["reward"] == pytest.approx(-0.5)


def test_judge_empty_shot_allows_negative_never_positive_without_bar(tmp_path, monkeypatch):
    _write_pending_batch(
        tmp_path,
        [
            dict(actions=["mouse_right"], cursor=[0.5, 0.5]),
            dict(actions=["mouse_right"], cursor=[0.5, 0.5]),
        ],
    )
    calls = []

    def fake_guard(state, **kwargs):
        calls.append(dict(kwargs))
        if kwargs["outcome"] == "failure":
            return -kwargs["strength"] / 3
        return kwargs["strength"] / 3 if kwargs["outcome"] == "success" else None

    _install_mock_guard(monkeypatch, fake_guard)
    with patch.object(judge.boss_review, "api_key", return_value="mock"), \
            patch.object(judge, "_panel", return_value=False), \
            patch("play_runtime.skill_bar.identify", return_value=None), \
            patch.object(judge, "_request", side_effect=[("success", 3, "none"), ("failure", 2, "none")]):
        res = judge.judge_pending(tmp_path, threading.Event(), lambda _: None)

    assert res == dict(judged=2, accepted=1, unknown=1, failed=0, pending=0)
    assert calls[0]["outcome"] == "unknown"
    assert calls[1]["outcome"] == "failure"
    assert calls[1]["before_bar"] is None and calls[1]["after_bar"] is None
    saved = tmp_path / "vision_feedback" / "api_opp" / "manifest.jsonl"
    records = [json.loads(line) for line in saved.read_text(encoding="utf8").splitlines()]
    assert len(records) == 1
    assert records[0]["actions"] == ["mouse_right"]
    assert records[0]["reward"] == pytest.approx(-2 / 3)


def test_judge_compound_movement_credits_only_responsible_actions(tmp_path, monkeypatch):
    _write_pending_batch(
        tmp_path,
        [
            dict(actions=["move_left", "mouse_right"], cursor=[0.4, 0.4]),
            dict(actions=["move_left", "move_up", "mouse_right"], cursor=[0.4, 0.4]),
            dict(actions=["move_right", "dodge"], cursor=None),
            dict(actions=["move_left", "skill_6"], cursor=[0.3, 0.3]),
        ],
    )
    _install_mock_guard(
        monkeypatch,
        lambda state, *, outcome, strength, **_: (
            strength / 3 if outcome == "success" else (-strength / 3 if outcome == "failure" else None)
        ),
    )

    def fake_identify(_frame, slot):
        return "Escape_Shot" if slot == 6 else None

    with patch.object(judge.boss_review, "api_key", return_value="mock"), \
            patch.object(judge, "_panel", return_value=False), \
            patch("play_runtime.skill_bar.identify", side_effect=fake_identify), \
            patch.object(judge, "_request", side_effect=[
                ("success", 2, "walk"),
                ("failure", 3, "walk"),
                ("success", 3, "roll"),
                ("success", 3, "escape_shot"),
            ]):
        res = judge.judge_pending(tmp_path, threading.Event(), lambda _: None)

    assert res == dict(judged=4, accepted=4, unknown=0, failed=0, pending=0)
    saved = tmp_path / "vision_feedback" / "api_opp" / "manifest.jsonl"
    records = [json.loads(line) for line in saved.read_text(encoding="utf8").splitlines()]
    assert [r["actions"] for r in records] == [
        ["move_left"],
        ["move_left", "move_up"],
        ["dodge"],
        ["skill_6"],
    ]
    assert [r["evasion"] for r in records] == ["walk", "walk", "roll", "escape_shot"]


def test_judge_separates_api_error_vs_local_validation_diagnostics(tmp_path, monkeypatch):
    _write_pending_batch(
        tmp_path,
        [
            dict(actions=[], cursor=None),
            dict(actions=["move_up"], cursor=None),
        ],
    )
    _install_mock_guard(monkeypatch, Mock(return_value=-0.5))
    statuses = []
    with patch.object(judge.boss_review, "api_key", return_value="mock"), \
            patch.object(judge, "_panel", return_value=False), \
            patch.object(judge, "_request", side_effect=OSError("secret_token")):
        res = judge.judge_pending(tmp_path, threading.Event(), statuses.append)

    assert set(res) == {"judged", "accepted", "unknown", "failed", "pending"}
    assert res["failed"] == 2
    assert res["pending"] == 1
    ledger_text = (tmp_path / "vision_judge.json").read_text(encoding="utf8")
    assert "secret_token" not in ledger_text
    ledger = json.loads(ledger_text)
    assert ledger["diagnostics"]["local_validation"] == 1
    assert ledger["diagnostics"]["api_errors"] == 1
    assert ledger["diagnostics"]["last_run"] == {"api_errors": 1, "local_validation": 1}
    assert any("API" in msg and "로컬" in msg for msg in statuses)


def test_judge_prompt_and_budget_safeguards():
    prompt = judge._PROMPT.lower()
    assert judge._TOTAL_DAILY == 10_000
    for token in ("idle_attack", "idle_evade", "idle_move", "waiting", "cooldown", "loading", "retreat"):
        assert token in prompt


def test_judge_integrates_real_reward_guard_cooldown_and_persistence(tmp_path):
    _write_pending_batch(
        tmp_path,
        [
            dict(actions=[], cursor=None, opportunity="idle_attack", t=10.0),
            dict(actions=[], cursor=None, opportunity="idle_evade", t=11.0),
            dict(actions=[], cursor=None, opportunity="idle_move", t=15.0),
        ],
    )
    with patch.object(judge.boss_review, "api_key", return_value="mock"), \
            patch.object(judge, "_panel", return_value=False), \
            patch.object(judge, "_request", side_effect=[
                ("failure", 2, "none"),
                ("failure", 3, "none"),
                ("failure", 3, "none"),
            ]):
        res = judge.judge_pending(tmp_path, threading.Event(), lambda _: None)

    assert res == dict(judged=3, accepted=2, unknown=1, failed=0, pending=0)
    saved = tmp_path / "vision_feedback" / "api_opp" / "manifest.jsonl"
    records = [json.loads(line) for line in saved.read_text(encoding="utf8").splitlines()]
    assert [r["actions"] for r in records] == [["idle_attack"], ["idle_move"]]
    assert all(r["cursor"] is None and r["reward"] < 0 for r in records)
    ledger = json.loads((tmp_path / "vision_judge.json").read_text(encoding="utf8"))
    assert ledger["reward_guard"]["v"] == 1
    assert ledger["reward_guard"]["penalty_t"] == 15.0

