import ast
import json
from pathlib import Path
import socket
import threading
import time
import urllib.request
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from play_runtime import demo_recording as demo
from play_runtime import economy_evidence as econ


def _make_frame(fill=110):
    return np.full((576, 960, 3), fill, dtype=np.uint8)


def _read_jsonl(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_sanitizer_strips_forbidden_privacy_fields_and_rejects_raw_text():
    raw_record = {
        "schema_version": 1,
        "time": "2026-12-23T17:25:00.000+09:00",
        "recording_t": 12.345,
        "seq": 1,
        "session_hash": "0123456789abcdef",
        "observation_id": "fedcba9876543210",
        "source": "manual_recording_readonly",
        "event": "currency_observation",
        "panels": ["inventory", "stash"],
        "stash_kind": "personal_stash",
        "tab_kind": "currency",
        "tab_hash": "abcdef0123456789",
        "currency": "exalted",
        "observed_count": 7,
        "exalted_count": 7,
        "observed_delta": None,
        "exalted_delta": None,
        "corroborated": False,
        "observation_corroborated": False,
        "corroboration_frames": 1,
        "verified": False,
        "total_inventory_verified": False,
        "scope": "single_stack_tooltip",
        "provenance": "unobserved",
        "insufficiency": ["single_stack_only", "single_tab_only", "uncorroborated_single_read", "unobserved_provenance"],
        "counts": {"bag_occupied_cells": 4, "bag_free_cells": 56},
        "gear_unchanged": True,
        "frame_hash": "1122334455667788",
        "evidence_crop": "ev_1122334455667788.jpg",
        "evidence_crop_hash": "8877665544332211",
        "linked_observation_id": None,
        "raw_text": "SECRET_WHISPER_FROM_PLAYER",
        "chat": "hello trade me",
        "account_name": "TopSecretAccount#1234",
        "cursor": [0.51, 0.42],
        "label_xywh": [410, 220, 90, 16],
        "api_key": "sk-secret-key-99999",
        "full_frame_path": "C:/Users/Private/screen.png",
    }
    clean = econ.sanitize_record(raw_record)
    dumped = json.dumps(clean, ensure_ascii=False)
    for forbidden in (
        "SECRET_WHISPER_FROM_PLAYER",
        "hello trade me",
        "TopSecretAccount",
        "sk-secret-key-99999",
        "C:/Users/Private",
        "cursor",
        "label_xywh",
        "raw_text",
        "account_name",
        "api_key",
        "full_frame_path",
    ):
        assert forbidden not in dumped
    assert clean["exalted_count"] == 7
    assert clean["currency"] == "exalted"
    assert clean["verified"] is False


def test_masked_crop_bounds_and_chat_zone_exclusion():
    frame = _make_frame(140)
    assert econ.extract_masked_item_crop(frame, "ground_label", box=(50, 350, 80, 18)) is None
    assert econ.extract_masked_item_crop(frame, "ground_label", box=(300, 20, 80, 18)) is None
    assert econ.extract_masked_item_crop(frame, "ground_label", box=(830, 150, 80, 18)) is None

    safe_label = econ.extract_masked_item_crop(frame, "ground_label", box=(480, 260, 70, 16))
    assert safe_label is not None
    assert safe_label.shape[0] <= 180 and safe_label.shape[1] <= 220

    tooltip_crop = econ.extract_masked_item_crop(frame, "currency_tooltip", box=(220, 130, 120, 90))
    assert tooltip_crop is not None
    assert tooltip_crop.shape[0] <= 180 and tooltip_crop.shape[1] <= 220


def test_router_stash_navigation_vs_guild_vs_single_and_corroborated_exalted():
    router = econ.EvidenceRouter(session_id="test-session-1")

    nav_rows = router.route_panel(
        t=1.0,
        panels=["inventory", "stash"],
        stash_kind="personal_stash",
        raw_tab_name="화폐",
        observed_tabs_count=1,
        currency_read=None,
        bag_occupied=5,
        bag_free=55,
        changed_stack_count=0,
        gear_unchanged=True,
        gold_observed=None,
        frame_hash="aaaa000000000001",
    )
    assert len(nav_rows) == 1
    assert nav_rows[0]["event"] == "stash_observation"
    assert nav_rows[0]["exalted_count"] is None
    assert nav_rows[0]["corroborated"] is False
    assert nav_rows[0]["verified"] is False
    assert "navigation_only" in nav_rows[0]["insufficiency"]
    assert "single_tab_only" in nav_rows[0]["insufficiency"]

    guild_rows = router.route_panel(
        t=1.5,
        panels=["inventory", "stash"],
        stash_kind="guild_stash",
        raw_tab_name="화폐",
        observed_tabs_count=1,
        currency_read=("엑잘티드 오브", 99),
        bag_occupied=5,
        bag_free=55,
        changed_stack_count=0,
        gear_unchanged=True,
        gold_observed=None,
        frame_hash="aaaa000000000002",
    )
    assert len(guild_rows) == 1
    assert guild_rows[0]["stash_kind"] == "guild_stash"
    assert guild_rows[0]["exalted_count"] is None
    assert guild_rows[0]["verified"] is False
    assert "guild_stash_excluded" in guild_rows[0]["insufficiency"]

    first_ex = router.route_panel(
        t=2.0,
        panels=["inventory", "stash"],
        stash_kind="personal_stash",
        raw_tab_name="화폐",
        observed_tabs_count=1,
        currency_read=("엑잘티드 오브", 12),
        bag_occupied=5,
        bag_free=55,
        changed_stack_count=0,
        gear_unchanged=True,
        gold_observed=None,
        frame_hash="aaaa000000000003",
    )
    assert len(first_ex) == 1
    assert first_ex[0]["event"] == "currency_observation"
    assert first_ex[0]["currency"] == "exalted"
    assert first_ex[0]["observed_count"] == 12
    assert first_ex[0]["exalted_count"] == 12
    assert first_ex[0]["corroborated"] is False
    assert first_ex[0]["corroboration_frames"] == 1
    assert first_ex[0]["verified"] is False
    assert "uncorroborated_single_read" in first_ex[0]["insufficiency"]
    assert "single_tab_only" in first_ex[0]["insufficiency"]

    second_ex = router.route_panel(
        t=2.4,
        panels=["inventory", "stash"],
        stash_kind="personal_stash",
        raw_tab_name="화폐",
        observed_tabs_count=1,
        currency_read=("엑잘티드 오브", 12),
        bag_occupied=5,
        bag_free=55,
        changed_stack_count=0,
        gear_unchanged=True,
        gold_observed=None,
        frame_hash="aaaa000000000004",
    )
    assert len(second_ex) == 1
    assert second_ex[0]["event"] == "currency_observation"
    assert second_ex[0]["currency"] == "exalted"
    assert second_ex[0]["exalted_count"] == 12
    assert second_ex[0]["corroborated"] is True
    assert second_ex[0]["corroboration_frames"] == 2
    assert second_ex[0]["verified"] is False
    assert second_ex[0]["total_inventory_verified"] is False
    assert second_ex[0]["scope"] == "single_tab"
    assert "uncorroborated_single_read" not in second_ex[0]["insufficiency"]
    assert "single_tab_only" in second_ex[0]["insufficiency"]
    assert "unobserved_provenance" in second_ex[0]["insufficiency"]


def test_router_never_converts_non_exalted_or_estimated_prices():
    router = econ.EvidenceRouter(session_id="test-session-2")
    for idx, ts in enumerate((1.0, 1.4)):
        rows = router.route_panel(
            t=ts,
            panels=["inventory", "stash"],
            stash_kind="personal_stash",
            raw_tab_name="화폐",
            observed_tabs_count=1,
            currency_read=("신성한 오브", 3),
            bag_occupied=2,
            bag_free=58,
            changed_stack_count=0,
            gear_unchanged=True,
            gold_observed=None,
            frame_hash=f"bbbb00000000000{idx}",
        )
        assert len(rows) == 1
        assert rows[0]["currency"] == "divine"
        assert rows[0]["observed_count"] == 3
        assert rows[0]["exalted_count"] is None
        assert rows[0]["exalted_delta"] is None
        assert "non_exalted_currency" in rows[0]["insufficiency"]
        assert "estimated_price_excluded" in rows[0]["insufficiency"]


def test_router_deposit_conversion_vendor_receipt_and_ground_loot():
    router = econ.EvidenceRouter(session_id="test-session-3")

    loot_rows = router.route_loot_label(
        t=0.5,
        ocr_rows=[{"text": "엑잘티드 오브"}],
        frame_hash="cccc000000000001",
    )
    assert len(loot_rows) == 1
    assert loot_rows[0]["event"] == "loot_label_observation"
    assert loot_rows[0]["currency"] == "exalted"
    assert loot_rows[0]["exalted_count"] is None
    assert loot_rows[0]["verified"] is False
    assert "ground_label_only" in loot_rows[0]["insufficiency"]
    assert "pickup_unconfirmed" in loot_rows[0]["insufficiency"]
    assert "settlement_unconfirmed" in loot_rows[0]["insufficiency"]
    assert "엑잘티드" not in json.dumps(loot_rows[0], ensure_ascii=False)

    router.route_panel(
        t=1.0,
        panels=["inventory", "stash"],
        stash_kind="personal_stash",
        raw_tab_name="화폐",
        observed_tabs_count=1,
        currency_read=("엑잘티드 오브", 10),
        bag_occupied=6,
        bag_free=54,
        changed_stack_count=0,
        gear_unchanged=True,
        gold_observed=None,
        frame_hash="cccc000000000002",
    )
    router.route_panel(
        t=1.4,
        panels=["inventory", "stash"],
        stash_kind="personal_stash",
        raw_tab_name="화폐",
        observed_tabs_count=1,
        currency_read=("엑잘티드 오브", 10),
        bag_occupied=6,
        bag_free=54,
        changed_stack_count=0,
        gear_unchanged=True,
        gold_observed=None,
        frame_hash="cccc000000000003",
    )

    dep_rows = router.route_panel(
        t=2.0,
        panels=["inventory", "stash"],
        stash_kind="personal_stash",
        raw_tab_name="화폐",
        observed_tabs_count=1,
        currency_read=("엑잘티드 오브", 11),
        bag_occupied=5,
        bag_free=55,
        changed_stack_count=1,
        gear_unchanged=True,
        gold_observed=None,
        frame_hash="cccc000000000004",
    )
    dep_events = {r["event"]: r for r in dep_rows}
    assert "stash_deposit_observation" in dep_events
    assert dep_events["stash_deposit_observation"]["counts"]["bag_delta_cells"] == -1
    assert dep_events["stash_deposit_observation"]["verified"] is False
    assert "conversion_observation" not in dep_events

    conv_rows = router.route_panel(
        t=2.4,
        panels=["inventory", "stash"],
        stash_kind="personal_stash",
        raw_tab_name="화폐",
        observed_tabs_count=1,
        currency_read=("엑잘티드 오브", 11),
        bag_occupied=5,
        bag_free=55,
        changed_stack_count=0,
        gear_unchanged=True,
        gold_observed=None,
        frame_hash="cccc000000000005",
    )
    conv_events = {r["event"]: r for r in conv_rows}
    assert "conversion_observation" in conv_events
    conv = conv_events["conversion_observation"]
    assert conv["currency"] == "exalted"
    assert conv["observed_delta"] == 1
    assert conv["exalted_delta"] == 1
    assert conv["corroborated"] is True
    assert conv["verified"] is False
    assert conv["total_inventory_verified"] is False
    assert "single_tab_only" in conv["insufficiency"]
    assert "unobserved_provenance" in conv["insufficiency"]

    router.route_panel(
        t=4.0,
        panels=["inventory", "vendor"],
        stash_kind="none",
        raw_tab_name="",
        observed_tabs_count=0,
        currency_read=None,
        bag_occupied=5,
        bag_free=55,
        changed_stack_count=0,
        gear_unchanged=True,
        gold_observed=1000,
        frame_hash="cccc000000000006",
    )
    receipt_rows = router.route_panel(
        t=4.5,
        panels=["inventory", "vendor"],
        stash_kind="none",
        raw_tab_name="",
        observed_tabs_count=0,
        currency_read=None,
        bag_occupied=3,
        bag_free=57,
        changed_stack_count=0,
        gear_unchanged=True,
        gold_observed=1450,
        frame_hash="cccc000000000007",
    )
    assert len(receipt_rows) == 1
    assert receipt_rows[0]["event"] == "vendor_receipt_observation"
    assert receipt_rows[0]["counts"]["gold_delta"] == 450
    assert receipt_rows[0]["counts"]["bag_delta_cells"] == -2
    assert receipt_rows[0]["exalted_count"] is None
    assert receipt_rows[0]["verified"] is False
    assert "gold_receipt_not_exalted" in receipt_rows[0]["insufficiency"]


def test_router_abstains_on_incomplete_gear_change_or_continuity_reset():
    router = econ.EvidenceRouter(session_id="test-session-4")

    assert router.route_panel(
        t=1.0,
        panels=["inventory"],
        stash_kind="none",
        raw_tab_name="",
        observed_tabs_count=0,
        currency_read=None,
        bag_occupied=None,
        bag_free=None,
        changed_stack_count=0,
        gear_unchanged=None,
        gold_observed=None,
        frame_hash="dddd000000000001",
    ) == []

    assert router.route_loot_label(
        t=1.2,
        ocr_rows=[],
        frame_hash="dddd000000000002",
    ) == []

    r1 = router.route_panel(
        t=2.0,
        panels=["inventory", "stash"],
        stash_kind="personal_stash",
        raw_tab_name="화폐",
        observed_tabs_count=1,
        currency_read=("엑잘티드 오브", 5),
        bag_occupied=4,
        bag_free=56,
        changed_stack_count=0,
        gear_unchanged=True,
        gold_observed=None,
        frame_hash="dddd000000000003",
    )
    assert r1[0]["corroborated"] is False

    router.reset_continuity()

    r2 = router.route_panel(
        t=2.4,
        panels=["inventory", "stash"],
        stash_kind="personal_stash",
        raw_tab_name="화폐",
        observed_tabs_count=1,
        currency_read=("엑잘티드 오브", 5),
        bag_occupied=4,
        bag_free=56,
        changed_stack_count=0,
        gear_unchanged=True,
        gold_observed=None,
        frame_hash="dddd000000000004",
    )
    assert r2[0]["corroborated"] is False

    r3 = router.route_panel(
        t=2.8,
        panels=["inventory", "stash"],
        stash_kind="personal_stash",
        raw_tab_name="화폐",
        observed_tabs_count=1,
        currency_read=("엑잘티드 오브", 5),
        bag_occupied=3,
        bag_free=57,
        changed_stack_count=1,
        gear_unchanged=False,
        gold_observed=None,
        frame_hash="dddd000000000005",
    )
    assert all(row["event"] != "stash_deposit_observation" for row in r3)
    assert r3[0]["corroborated"] is False
    assert "gear_changed_or_unverified" in r3[0]["insufficiency"]


def test_collector_is_nonblocking_bounded_throttled_and_writes_to_data_root(tmp_path):
    started = threading.Event()
    release = threading.Event()
    calls = []

    def slow_analyzer(kind, frame, prev_frame, panels, box):
        calls.append(kind)
        started.set()
        release.wait(timeout=1.0)
        return {
            "stash_kind": "personal_stash",
            "raw_tab_name": "화폐",
            "observed_tabs_count": 1,
            "currency_read": ("엑잘티드 오브", 4),
            "bag_occupied": 2,
            "bag_free": 58,
            "changed_stack_count": 0,
            "gear_unchanged": True,
            "gold_observed": None,
            "crop_box": (210, 120, 120, 80),
        }

    collector = econ.EconomyEvidenceCollector(
        tmp_path,
        analyzer=slow_analyzer,
        max_queue=2,
        panel_interval_sec=0.05,
        loot_interval_sec=0.05,
    )
    frame = _make_frame(125)
    t0 = time.monotonic()
    for i in range(10):
        collector.observe_panel(frame, 1.0 + i * 0.1, ["inventory", "stash"])
    elapsed = time.monotonic() - t0
    assert elapsed < 0.08
    assert started.wait(timeout=0.5)
    assert collector.dropped_count >= 1
    release.set()
    collector.close(timeout=1.0)

    out_path = tmp_path / "economy_evidence.jsonl"
    rows = _read_jsonl(out_path)
    assert 1 <= len(rows) <= 3
    assert rows[0]["event"] == "currency_observation"
    assert rows[0]["currency"] == "exalted"
    assert rows[0]["verified"] is False
    assert not any(k in rows[0] for k in ("cursor", "label_xywh", "raw_text", "account_name"))
    if rows[0].get("evidence_crop"):
        crop_path = tmp_path / "economy_evidence_crops" / rows[0]["evidence_crop"]
        assert crop_path.is_file()
        crop_img = cv2.imread(str(crop_path))
        assert crop_img is not None
        assert crop_img.shape[0] <= 180 and crop_img.shape[1] <= 220


def test_collector_abstains_on_invalid_frame_without_creating_file(tmp_path):
    collector = econ.EconomyEvidenceCollector(tmp_path, analyzer=Mock(side_effect=AssertionError))
    assert collector.observe_panel(None, 1.0, ["inventory", "stash"]) is False
    assert collector.observe_panel(np.zeros((100, 100, 3), dtype=np.uint8), 1.0, ["inventory", "stash"]) is False
    assert collector.observe_panel(_make_frame(), 1.0, ["observation"]) is False
    assert collector.observe_loot(None, 1.0, (480, 260, 60, 16)) is False
    collector.close(timeout=0.5)
    assert not (tmp_path / "economy_evidence.jsonl").exists()


def test_demo_recorder_integrates_readonly_evidence_and_guards_device_and_network(tmp_path):
    frame = _make_frame(130)
    calls = {"n": 0}

    class StashSource:
        def start(self):
            pass

        def close(self):
            pass

        def read(self, **kwargs):
            calls["n"] += 1
            if calls["n"] > 3:
                return dict(ok=False, error="NO_FRESH_FRAME"), None
            img = frame.copy()
            img[150, 250 + calls["n"]] = (10, 20, 30)
            return (
                dict(
                    ok=True,
                    gameHwnd=7,
                    cropFallback=False,
                    cropX=0,
                    cropY=0,
                    cropWidth=960,
                    cropHeight=576,
                    cursorX=760,
                    cursorY=360,
                    captureStart=float(calls["n"]),
                ),
                img,
            )

    def fake_analyzer(kind, cur_frame, prev_frame, panels, box):
        return {
            "stash_kind": "personal_stash",
            "raw_tab_name": "화폐",
            "observed_tabs_count": 1,
            "currency_read": ("엑잘티드 오브", 8),
            "bag_occupied": 3,
            "bag_free": 57,
            "changed_stack_count": 0,
            "gear_unchanged": True,
            "gold_observed": None,
            "crop_box": (220, 130, 110, 80),
        }

    rec = demo.DemoRecorder(tmp_path)
    flag = tmp_path / "stop.flag"
    flag.write_text("ok", encoding="utf-8")
    baseline = demo._flags([flag])

    def target_fn(t):
        return t if calls["n"] < 3 else None

    def make_collector(root):
        return econ.EconomyEvidenceCollector(
            root,
            analyzer=fake_analyzer,
            panel_interval_sec=0.0,
            loot_interval_sec=0.0,
        )

    with patch.object(demo, "_verify"), \
            patch.object(demo, "GameFrames", return_value=StashSource()), \
            patch.object(demo, "_target", side_effect=target_fn), \
            patch.object(demo, "_client", return_value=(0, 0, 960, 576)), \
            patch.object(demo, "_human_screen", return_value=["inventory", "stash"]), \
            patch.object(demo, "_down", return_value=False), \
            patch.object(demo, "EconomyEvidenceCollector", side_effect=make_collector), \
            patch.object(urllib.request, "urlopen", side_effect=AssertionError("no network")), \
            patch.object(socket, "create_connection", side_effect=AssertionError("no socket")), \
            patch("play_runtime.poe2_local_reflex_bot.call_worker", side_effect=AssertionError("no device input")):
        original_publish = rec._publish

        def stop_on_pause(stage, reason="", *args, **kwargs):
            original_publish(stage, reason, *args, **kwargs)
            if stage == "paused" and reason == "focus_lost":
                rec._stop.set()

        with patch.object(rec, "_publish", side_effect=stop_on_pause):
            rec._run(None, [flag], baseline, {1: "mouse_left"}, (7, 1, 2))

    rows = _read_jsonl(tmp_path / "economy_evidence.jsonl")
    assert len(rows) >= 2
    assert any(r["event"] == "currency_observation" and r["corroborated"] is True for r in rows)
    assert all(r["verified"] is False for r in rows)
    assert all(r["total_inventory_verified"] is False for r in rows)
    assert all(r["event_type"] == "unverified_observation" for r in rows)
    assert all(r["snapshot"]["all_tabs_confirmed"] is False for r in rows)


def test_exalted_rewards_contract_compatibility_never_mints_rewards(tmp_path):
    from play_runtime import exalted_rewards as er

    assert econ.EVIDENCE_FILENAME == er.EVIDENCE_FILENAME
    assert econ.SCHEMA_VERSION == er.SCHEMA_VERSION

    frame_a = _make_frame(120)
    frame_b = _make_frame(120)
    frame_b[160, 260] = (10, 40, 70)

    def analyzer(kind, cur_frame, prev_frame, panels, box):
        return {
            "stash_kind": "personal_stash",
            "raw_tab_name": "화폐",
            "observed_tabs_count": 1,
            "currency_read": ("엑잘티드 오브", 15),
            "bag_occupied": 1,
            "bag_free": 59,
            "changed_stack_count": 0,
            "gear_unchanged": True,
            "gold_observed": None,
            "crop_box": (220, 130, 100, 70),
        }

    collector = econ.EconomyEvidenceCollector(
        tmp_path,
        analyzer=analyzer,
        panel_interval_sec=0.0,
        loot_interval_sec=0.0,
    )
    collector.observe_panel(frame_a, 1.0, ["inventory", "stash"])
    collector.observe_panel(frame_b, 1.4, ["inventory", "stash"])
    collector.close(timeout=1.0)

    rows = _read_jsonl(tmp_path / er.EVIDENCE_FILENAME)
    assert len(rows) == 2
    for row in rows:
        assert row["schema_version"] == er.SCHEMA_VERSION
        assert row["event_type"] not in er.EVENT_TYPES
        assert row["event_type"] == "unverified_observation"
        assert er.is_valid_digest(row["frame_digest"])
        assert er.is_exalted_orb_name(row["currency_name"])
        assert row["snapshot"]["all_tabs_confirmed"] is False
        assert row["evidence"]["partial_ocr"] is True
        assert row["verified"] is False
        assert "single_tab_only" in row["insufficiency"]
        assert "unobserved_provenance" in row["insufficiency"]
        for pii in ("account_id", "character_id", "league", "raw_text"):
            assert pii not in row

    try:
        evaluated = er.evaluate_evidence(tmp_path)
    except NotImplementedError:
        return
    assert evaluated["points_by_digest"] == {}
    assert evaluated["total_points"] == 0


def test_demo_recorder_routes_loot_click_without_persisting_coordinates_or_raw_text(tmp_path):
    frame = _make_frame(135)
    calls = {"n": 0}

    class LootSource:
        def start(self):
            pass

        def close(self):
            pass

        def read(self, **kwargs):
            calls["n"] += 1
            if calls["n"] > 3:
                return dict(ok=False, error="NO_FRESH_FRAME"), None
            return (
                dict(
                    ok=True,
                    gameHwnd=7,
                    cropFallback=False,
                    cropX=0,
                    cropY=0,
                    cropWidth=960,
                    cropHeight=576,
                    cursorX=500,
                    cursorY=265,
                    captureStart=float(calls["n"]),
                ),
                frame.copy(),
            )

    bot = Mock()
    bot.detect_ground_loot_label_candidates_bgr.return_value = [(480, 260, 70, 16)]

    def fake_analyzer(kind, cur_frame, prev_frame, panels, box):
        assert kind == "loot"
        return {
            "ocr_rows": [{"text": "엑잘티드 오브"}],
            "crop_box": box,
        }

    def make_collector(root):
        return econ.EconomyEvidenceCollector(
            root,
            analyzer=fake_analyzer,
            panel_interval_sec=0.0,
            loot_interval_sec=0.0,
        )

    rec = demo.DemoRecorder(tmp_path)
    flag = tmp_path / "stop.flag"
    flag.write_text("ok", encoding="utf-8")
    baseline = demo._flags([flag])

    def down(code):
        return code == 1 and calls["n"] == 2

    def target_fn(t):
        return t if calls["n"] < 3 else None

    with patch.object(demo, "_verify"), \
            patch.object(demo, "GameFrames", return_value=LootSource()), \
            patch.object(demo, "_target", side_effect=target_fn), \
            patch.object(demo, "_client", return_value=(0, 0, 960, 576)), \
            patch.object(demo, "_human_screen", return_value=[]), \
            patch.object(demo, "_down", side_effect=down), \
            patch.object(demo, "EconomyEvidenceCollector", side_effect=make_collector):
        original_publish = rec._publish

        def stop_on_pause(stage, reason="", *args, **kwargs):
            original_publish(stage, reason, *args, **kwargs)
            if stage == "paused" and reason == "focus_lost":
                rec._stop.set()

        with patch.object(rec, "_publish", side_effect=stop_on_pause):
            rec._run(bot, [flag], baseline, {1: "mouse_left"}, (7, 1, 2))

    rows = _read_jsonl(tmp_path / "economy_evidence.jsonl")
    assert len(rows) == 1
    row = rows[0]
    assert row["event"] == "loot_label_observation"
    assert row["currency"] == "exalted"
    assert row["exalted_count"] is None
    assert row["verified"] is False
    dumped = json.dumps(row, ensure_ascii=False)
    for forbidden in ("label_xywh", "cursor", "480", "260", "엑잘티드"):
        assert forbidden not in dumped


def test_economy_evidence_module_has_no_device_input_or_network_imports_or_calls():
    source_path = Path(econ.__file__)
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    forbidden_modules = {
        "urllib",
        "requests",
        "http",
        "socket",
        "ctypes",
        "pyperclip",
        "pyautogui",
        "pynput",
        "win32api",
        "win32gui",
        "win32con",
        "win32clipboard",
    }
    forbidden_names = {
        "SendInput",
        "mouse_event",
        "keybd_event",
        "SetCursorPos",
        "call_worker",
        "urlopen",
        "OpenClipboard",
        "GetClipboardData",
        "DEFAULT_CURRENCY_RATES_EX",
        "compute_currency_net_worth",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                assert root_mod not in forbidden_modules, f"forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            assert mod not in forbidden_modules, f"forbidden from-import: {node.module}"
            assert not (node.module or "").endswith("computer"), "must not import computer.py"
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden_names, f"forbidden symbol: {node.id}"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_names, f"forbidden attribute: {node.attr}"
