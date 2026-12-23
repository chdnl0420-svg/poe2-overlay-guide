from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

import mcp_server
from play_runtime import economy_action_link as eal
from play_runtime import exalted_confirmations as ec
from play_runtime import exalted_rewards as er
from play_runtime import guide_control
from play_runtime.learning_page import LearningPage


def _hex64(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _hex32(label: str) -> str:
    return _hex64(label)[:32]


def _hex16(label: str) -> str:
    return _hex64(label)[:16]


def _make_jpeg_bytes(seed: int) -> bytes:
    color = ((seed * 37) % 256, (seed * 73) % 256, (seed * 19) % 256)
    img = Image.new("RGB", (48, 32), color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    raw = buf.getvalue()
    assert raw.startswith(b"\xff\xd8") and raw.endswith(b"\xff\xd9")
    return raw


def _load_overlay_methods():
    source = Path(__file__).resolve().parents[1] / "overlay_ui.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    window = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Poe2OverlayWindow"
    )
    wanted = {"_handle_play_command", "_focus_self_for_vision_practice"}
    methods = [
        node
        for node in window.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    scope = {"re": __import__("re")}
    exec(compile(ast.Module(methods, []), str(source), "exec"), scope)
    return scope


def _write_baseline(
    root: Path,
    *,
    reported_count: int = 100,
    recorded_at: str = "2026-12-23T10:00:00+09:00",
    account: str | None = "acct1",
    league: str | None = "Dawn",
) -> Path:
    payload: dict = {
        "version": 1,
        "currency": "exalted",
        "source": "user_reported",
        "reported_count": reported_count,
        "initial_points": 0,
        "status": "pending_reconciliation",
        "recorded_at": recorded_at,
    }
    if account is not None:
        payload["account"] = account
    if league is not None:
        payload["league"] = league
    target = root / "exalted_user_baseline.json"
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return target


def _obs_record(
    obs_label: str,
    *,
    seq: int,
    recording_t: float,
    timestamp: float,
    iso_time: str,
    exalted_count: int | None,
    session_label: str = "rec-session-1",
    tab_label: str | None = "currency-tab-1",
    frame_label: str | None = None,
    event: str = "currency_observation",
    stash_kind: str = "personal_stash",
    tab_kind: str = "currency",
    loot_category: str = "none",
    corroborated: bool = True,
    corroboration_frames: int = 2,
    gear_unchanged: bool | None = True,
    insufficiency: list[str] | None = None,
    linked_observation_id: str | None = None,
    extra: dict | None = None,
) -> dict:
    obs_id = _hex16(obs_label)
    session_hash = _hex16(session_label)
    tab_hash = _hex16(f"{session_hash}:{tab_label}") if tab_label else None
    frame_digest = _hex64(frame_label or f"raw-frame-{obs_label}")
    if insufficiency is None:
        insufficiency = ["single_tab_only", "unobserved_provenance"]
        if not corroborated and event != "loot_label_observation":
            insufficiency.extend(["single_stack_only", "uncorroborated_single_read"])
    row = {
        "schema_version": 1,
        "event_id": obs_id,
        "transaction_id": obs_id,
        "timestamp": timestamp,
        "time": iso_time,
        "recording_t": recording_t,
        "seq": seq,
        "session_hash": session_hash,
        "observation_id": obs_id,
        "source": "manual_recording_readonly",
        "event_type": "unverified_observation",
        "event": event,
        "panels": ["inventory", "stash"] if stash_kind != "none" else [],
        "stash_kind": stash_kind,
        "tab_kind": tab_kind,
        "tab_hash": tab_hash,
        "loot_category": loot_category,
        "currency": "exalted",
        "currency_name": "Exalted Orb",
        "observed_count": exalted_count,
        "exalted_count": exalted_count,
        "observed_delta": None,
        "exalted_delta": None,
        "corroborated": corroborated,
        "observation_corroborated": corroborated,
        "corroboration_frames": corroboration_frames,
        "verified": False,
        "total_inventory_verified": False,
        "scope": "single_tab" if corroborated and tab_kind == "currency" else "ground_label_only",
        "provenance": "unobserved",
        "insufficiency": list(insufficiency),
        "evidence": {
            "source_kind": "manual_recording_readonly",
            "ocr_ambiguous": not corroborated,
            "partial_ocr": True,
        },
        "snapshot": {
            "all_tabs_confirmed": False,
            "single_tab_only": True,
            "observed_tab_kind": tab_kind,
            "observed_tabs_count": 1,
        },
        "counts": {
            "bag_occupied_cells": 4,
            "bag_free_cells": 56,
            "observed_tabs_count": 1,
            "stack_changes_count": 0,
        },
        "gear_unchanged": gear_unchanged,
        "frame_hash": frame_digest[:16],
        "frame_digest": frame_digest,
        "evidence_crop": f"ev_{obs_id}.jpg",
        "evidence_crop_hash": obs_id,
        "linked_observation_id": linked_observation_id,
    }
    if extra:
        row.update(extra)
    return row


def _write_jsonl(path: Path, rows: list[dict | str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            if isinstance(row, str):
                stream.write(row + "\n")
            else:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


class EconomyConfirmMcpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["mcp-econ", "-platform", "offscreen"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "training"
        self.root.mkdir(parents=True, exist_ok=True)
        self.policy_dir = self.base / "vision-policy"
        self.policy_dir.mkdir(parents=True, exist_ok=True)
        (self.policy_dir / "candidate.pt").write_bytes(b"candidate-model")
        (self.policy_dir / "metrics.json").write_text('{"promoted": false}', encoding="utf-8")

        self.bridge = Mock()
        self.bridge.available.return_value = True
        self.bridge.model_ready.return_value = False
        self.bridge.practice_ready.return_value = True
        self.bridge.train_vision.return_value = "학습 완료"

        self.session = Mock()
        self.session.run.return_value = "종료"

        self.teacher = Mock()
        self.teacher.grade.return_value = {"graded": 1, "attempts": 1}

        modules = patch.dict(
            sys.modules,
            {
                "play_runtime.vision_bridge": self.bridge,
                "play_runtime.vision_session": self.session,
                "play_runtime.vision_teacher": self.teacher,
            },
        )
        modules.start()
        self.addCleanup(modules.stop)

        self.block_play = Mock(return_value=False)
        self.page = LearningPage(self.block_play, self.root)
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.shutdown)

        scope = _load_overlay_methods()
        cls = type("FakeOverlay", (), scope)
        self.overlay = cls()
        self.overlay._quitting = False
        self.overlay.learning_page = self.page
        self.overlay.play_chat = Mock()
        self.overlay.play_chat.session = None
        self.overlay.play_chat.recording_active = self.page.is_recording
        self.overlay.showNormal = Mock()
        self.overlay.raise_ = Mock()
        self.overlay.activateWindow = Mock()

        self.server = mcp_server.Poe2GuideMCPServer(base_dir=self.base)

    def _finish_worker(self):
        if self.page._worker:
            self.page._worker.join(2)
        self.app.processEvents()

    def _call_mcp_ipc(self, tool_name: str, arguments: dict | None = None):
        result_box = {}
        done = threading.Event()

        def client():
            try:
                result_box["resp"] = self.server.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": tool_name,
                            "arguments": arguments if arguments is not None else {},
                        },
                    }
                )
            finally:
                done.set()

        thread = threading.Thread(target=client, daemon=True)
        thread.start()
        deadline = time.monotonic() + 3.5
        while not done.is_set() and time.monotonic() < deadline:
            guide_control.dispatch(self.base, self.overlay._handle_play_command)
            self.app.processEvents()
            time.sleep(0.01)
        thread.join(2)
        self.assertTrue(done.is_set(), f"Timed out waiting for {tool_name}")
        resp = result_box["resp"]
        text = resp["result"]["content"][0]["text"]
        return resp["result"]["isError"], text

    def _add_ui_action_frame(
        self,
        *,
        folder_name: str,
        frame_filename: str,
        seed: int,
        recording_t: float,
        context: list[str],
        label_xywh: list[int] | None = None,
        write_manifest: bool = True,
        corrupt_jpeg: bool = False,
    ) -> tuple[Path, str, str]:
        folder = self.root / "ui_recordings" / folder_name
        frames = folder / "frames"
        frames.mkdir(parents=True, exist_ok=True)
        raw = b"NOT_A_REAL_JPEG_BYTES" if corrupt_jpeg else _make_jpeg_bytes(seed)
        img_path = frames / frame_filename
        img_path.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        row: dict = {
            "t": recording_t,
            "cursor": [0.5, 0.5],
            "buttons": ["mouse_left"],
            "ctrl": False,
            "frame": f"frames/{frame_filename}",
            "context": context,
        }
        if label_xywh is not None:
            row["label_xywh"] = label_xywh
        row_digest = eal.manifest_row_digest(row)
        if write_manifest:
            with (folder / "manifest.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        return img_path, digest, row_digest

    def _seed_standard_scenario(self):
        tz = timezone(timedelta(hours=9))
        base_dt = datetime(2026, 12, 23, 10, 0, 0, tzinfo=tz)
        _write_baseline(
            self.root,
            reported_count=100,
            recorded_at=base_dt.isoformat(),
            account="acct1",
            league="Dawn",
        )
        obs1 = _obs_record(
            "obs-100",
            seq=2,
            recording_t=2.0,
            timestamp=1798000000.0,
            iso_time=(base_dt + timedelta(minutes=5)).isoformat(),
            exalted_count=100,
        )
        obs2 = _obs_record(
            "obs-97",
            seq=4,
            recording_t=8.0,
            timestamp=1798000006.0,
            iso_time=(base_dt + timedelta(minutes=6)).isoformat(),
            exalted_count=97,
        )
        loot_obs = _obs_record(
            "obs-loot-1",
            seq=5,
            recording_t=12.0,
            timestamp=1798000010.0,
            iso_time=(base_dt + timedelta(minutes=7, seconds=10)).isoformat(),
            exalted_count=None,
            tab_label=None,
            event="loot_label_observation",
            stash_kind="none",
            tab_kind="none",
            loot_category="currency",
            corroborated=False,
            corroboration_frames=0,
            gear_unchanged=None,
            insufficiency=["ground_label_only", "pickup_unconfirmed", "settlement_unconfirmed"],
        )
        obs3 = _obs_record(
            "obs-99",
            seq=6,
            recording_t=15.0,
            timestamp=1798000013.0,
            iso_time=(base_dt + timedelta(minutes=8)).isoformat(),
            exalted_count=99,
        )
        _write_jsonl(self.root / er.EVIDENCE_FILENAME, [obs1, obs2, loot_obs, obs3])

        spend_jpg, spend_digest, spend_row_digest = self._add_ui_action_frame(
            folder_name="u1",
            frame_filename="00000001.jpg",
            seed=11,
            recording_t=8.0,
            context=["inventory", "stash"],
        )
        gain_jpg, gain_digest, gain_row_digest = self._add_ui_action_frame(
            folder_name="u1",
            frame_filename="00000002.jpg",
            seed=22,
            recording_t=12.0,
            context=["loot_click"],
            label_xywh=[200, 140, 80, 24],
        )
        act_spend = eal.build_action_ref(
            recording_session_hash=obs1["session_hash"],
            action_frame_digest=spend_digest,
            recording_t=8.0,
            captured_at=obs2["time"],
            dataset="ui_recordings",
            folder="u1",
            frame="frames/00000001.jpg",
            manifest_row_digest=spend_row_digest,
            action_kind="panel_click",
            context=["inventory", "stash"],
            observation_id=obs2["observation_id"],
        )
        act_gain = eal.build_action_ref(
            recording_session_hash=obs2["session_hash"],
            action_frame_digest=gain_digest,
            recording_t=12.0,
            captured_at=loot_obs["time"],
            dataset="ui_recordings",
            folder="u1",
            frame="frames/00000002.jpg",
            manifest_row_digest=gain_row_digest,
            action_kind="loot_click",
            context=["loot_click"],
            observation_id=loot_obs["observation_id"],
        )
        _write_jsonl(self.root / eal.ACTION_REFS_FILENAME, [act_spend, act_gain])
        return {
            "base_dt": base_dt,
            "obs1": obs1,
            "obs2": obs2,
            "loot_obs": loot_obs,
            "obs3": obs3,
            "act_spend": act_spend,
            "act_gain": act_gain,
            "spend_jpg": spend_jpg,
            "gain_jpg": gain_jpg,
            "spend_digest": spend_digest,
            "gain_digest": gain_digest,
        }

    def _valid_spend_args(self, fx: dict, **overrides) -> dict:
        args = {
            "user_confirmed": True,
            "permission_granted": True,
            "user_consent_statement": "직접 확인한 개인 화폐 탭 제작 소비 3엑잘 변동을 확정합니다.",
            "before_observation_id": fx["obs1"]["observation_id"],
            "after_observation_id": fx["obs2"]["observation_id"],
            "action_observation_id": fx["act_spend"]["action_observation_id"],
            "league": "Dawn",
            "account_id": "acct1",
            "character_id": "ranger_a",
            "currency_name": "Exalted Orb",
            "direction": "spend",
            "balance_before": 100,
            "balance_after": 97,
            "verified_amount": 3,
            "confirmed_at": (fx["base_dt"] + timedelta(minutes=6, seconds=30)).isoformat(),
            "source_provenance": {
                "provenance_id": "prov-spend-1",
                "kind": "crafting",
            },
            "final_evidence": {
                "evidence_kind": "finalized_consumption",
                "finalized": True,
                "consumed": True,
                "is_withdrawal": False,
                "is_internal_transfer": False,
                "is_cross_character": False,
                "is_exchange_loop": False,
                "reversible": False,
                "to_other_character": False,
                "returned_to_stash": False,
            },
        }
        args.update(overrides)
        return args

    def _valid_gain_args(self, fx: dict, **overrides) -> dict:
        args = {
            "user_confirmed": True,
            "permission_granted": True,
            "user_consent_statement": "직접 확인한 몬스터 드롭 2엑잘 획득 변동을 확정합니다.",
            "before_observation_id": fx["obs2"]["observation_id"],
            "after_observation_id": fx["obs3"]["observation_id"],
            "action_observation_id": fx["act_gain"]["action_observation_id"],
            "league": "Dawn",
            "account_id": "acct1",
            "character_id": "ranger_a",
            "currency_name": "엑잘티드 오브",
            "direction": "gain",
            "balance_before": 97,
            "balance_after": 99,
            "verified_amount": 2,
            "confirmed_at": (fx["base_dt"] + timedelta(minutes=8, seconds=30)).isoformat(),
            "source_provenance": {
                "provenance_id": "prov-gain-1",
                "kind": "monster_drop",
            },
            "final_evidence": {
                "evidence_kind": "earned_drop_receipt",
                "finalized": True,
                "is_redeposit": False,
                "from_own_stash": False,
                "from_other_character": False,
                "is_internal_transfer": False,
                "is_cross_character": False,
                "is_exchange_loop": False,
                "is_preexisting": False,
                "is_resale": False,
                "is_recirculation": False,
                "reversible": False,
            },
        }
        args.update(overrides)
        return args

    def test_tool_discovery_and_strict_mcp_boundary_validation(self):
        listed = self.server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        tools = {t["name"]: t for t in listed["result"]["tools"]}
        for name in ("get_pending_exalted_observations", "confirm_exalted_change"):
            self.assertIn(name, tools)
            self.assertIn(name, mcp_server.PLAY_TOOLS)
            self.assertIn(name, guide_control.ACTIONS)
            self.assertIn(name, guide_control.ARGS_ACTIONS)
            self.assertFalse(tools[name]["inputSchema"]["additionalProperties"])

        confirm_props = tools["confirm_exalted_change"]["inputSchema"]["properties"]
        for forbidden_prop in (
            "confirmed",
            "auto_scored",
            "signature",
            "reward",
            "points",
            "score",
            "frame_digest",
            "action_frame_digest",
            "recording_session_hash",
            "session_hash",
            "tab_hash",
            "path",
            "frame_path",
            "root",
            "confirmed_action",
        ):
            self.assertNotIn(forbidden_prop, confirm_props)

        fx = self._seed_standard_scenario()
        valid = self._valid_spend_args(fx)
        with patch.object(guide_control, "request") as ipc:
            bad_calls = [
                ("get_pending_exalted_observations", {"extra": 1}),
                ("get_pending_exalted_observations", {"limit": 0}),
                ("get_pending_exalted_observations", {"limit": True}),
                ("get_pending_exalted_observations", {"limit": 999}),
                ("confirm_exalted_change", {"confirmed": True}),
                ("confirm_exalted_change", {**valid, "signature": "fake-sig"}),
                ("confirm_exalted_change", {**valid, "reward": 1000}),
                ("confirm_exalted_change", {**valid, "frame_digest": fx["obs2"]["frame_digest"]}),
                ("confirm_exalted_change", {**valid, "action_frame_digest": fx["spend_digest"]}),
                ("confirm_exalted_change", {**valid, "recording_session_hash": fx["obs1"]["session_hash"]}),
                ("confirm_exalted_change", {**valid, "path": str(fx["spend_jpg"])}),
                ("confirm_exalted_change", {**valid, "confirmed_action": True}),
                ("confirm_exalted_change", {**valid, "user_confirmed": "true"}),
                ("confirm_exalted_change", {**valid, "permission_granted": False}),
                ("confirm_exalted_change", {**valid, "user_consent_statement": "   "}),
                ("confirm_exalted_change", {**valid, "action_observation_id": "not-32-hex"}),
                ("confirm_exalted_change", {**valid, "before_observation_id": "not-16-hex"}),
                ("confirm_exalted_change", {**valid, "verified_amount": 0}),
                ("confirm_exalted_change", {**valid, "verified_amount": True}),
            ]
            for tool_name, bad_args in bad_calls:
                resp = self.server.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": tool_name, "arguments": bad_args},
                    }
                )
                self.assertTrue(resp["result"]["isError"], (tool_name, bad_args))
            ipc.assert_not_called()

    def test_readonly_query_returns_facts_and_issued_ids_only_without_hashes_paths_or_screenshots(self):
        fx = self._seed_standard_scenario()
        files_before = {
            p.relative_to(self.root).as_posix(): p.read_bytes()
            for p in sorted(self.root.rglob("*"))
            if p.is_file()
        }

        is_err, text = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertFalse(is_err, text)
        data = json.loads(text)

        self.assertEqual(len(data["observations"]), 2)
        first, second = data["observations"]
        self.assertEqual(first["before_observation_id"], fx["obs1"]["observation_id"])
        self.assertEqual(first["after_observation_id"], fx["obs2"]["observation_id"])
        self.assertEqual(first["action_observation_id"], fx["act_spend"]["action_observation_id"])
        self.assertEqual(first["balance_before"], 100)
        self.assertEqual(first["balance_after"], 97)
        self.assertEqual(first["direction"], "spend")
        self.assertEqual(first["amount"], 3)
        self.assertEqual(first["action_kind"], "panel_click")
        self.assertEqual(first["context"], "inventory+stash")
        self.assertTrue(first["occurred_at"])
        self.assertTrue(first["required_missing_facts"])

        self.assertEqual(second["before_observation_id"], fx["obs2"]["observation_id"])
        self.assertEqual(second["after_observation_id"], fx["obs3"]["observation_id"])
        self.assertEqual(second["action_observation_id"], fx["act_gain"]["action_observation_id"])
        self.assertEqual(second["balance_before"], 97)
        self.assertEqual(second["balance_after"], 99)
        self.assertEqual(second["direction"], "gain")
        self.assertEqual(second["amount"], 2)
        self.assertEqual(second["action_kind"], "loot_click")
        self.assertEqual(second["context"], "loot_click")

        lowered = text.lower()
        for forbidden_value in (
            fx["obs1"]["session_hash"],
            fx["obs1"]["tab_hash"],
            fx["obs1"]["frame_digest"],
            fx["obs2"]["frame_digest"],
            fx["obs3"]["frame_digest"],
            fx["spend_digest"],
            fx["gain_digest"],
            fx["act_spend"]["manifest_row_digest"],
            fx["act_gain"]["manifest_row_digest"],
            "frame_digest",
            "action_frame_digest",
            "manifest_row_digest",
            "session_hash",
            "recording_session_hash",
            "tab_hash",
            "evidence_crop",
            "ui_recordings",
            "00000001.jpg",
            "acct1",
            str(self.root).lower(),
            "/9j/",
        ):
            self.assertNotIn(str(forbidden_value).lower(), lowered, f"Leaked {forbidden_value}")

        files_after = {
            p.relative_to(self.root).as_posix(): p.read_bytes()
            for p in sorted(self.root.rglob("*"))
            if p.is_file()
        }
        self.assertEqual(files_after, files_before)

    def test_honest_preflight_then_confirm_spend_and_gain_omits_legacy_frame_digest_and_updates_sidecar(self):
        fx = self._seed_standard_scenario()
        baseline_before = (self.root / "exalted_user_baseline.json").read_bytes()
        evidence_before = (self.root / er.EVIDENCE_FILENAME).read_bytes()
        refs_before = (self.root / eal.ACTION_REFS_FILENAME).read_bytes()

        is_err, pre_text = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertFalse(is_err, pre_text)
        self.assertEqual(len(json.loads(pre_text)["observations"]), 2)

        is_err, spend_text = self._call_mcp_ipc("confirm_exalted_change", self._valid_spend_args(fx))
        self.assertFalse(is_err, spend_text)
        spend_res = json.loads(spend_text)
        self.assertTrue(spend_res["confirmed"])
        self.assertEqual(spend_res["points_delta"], -3000)
        self.assertEqual(spend_res["total_points"], -3000)
        self.assertEqual(spend_res["ui_total_points"], -3000)
        self.assertEqual(spend_res["session_total_points"], 0)
        self.assertTrue(spend_res["sidecar_updated"])
        self.assertNotIn(fx["spend_digest"], spend_text)
        self.assertNotIn(fx["obs1"]["session_hash"], spend_text)

        is_err, gain_text = self._call_mcp_ipc("confirm_exalted_change", self._valid_gain_args(fx))
        self.assertFalse(is_err, gain_text)
        gain_res = json.loads(gain_text)
        self.assertTrue(gain_res["confirmed"])
        self.assertEqual(gain_res["points_delta"], 2000)
        self.assertEqual(gain_res["total_points"], -1000)
        self.assertEqual(gain_res["ui_total_points"], -1000)

        conf_path = self.root / ec.CONFIRMATIONS_FILENAME
        rows = [json.loads(line) for line in conf_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), 2)

        r_spend, r_gain = rows
        self.assertEqual(r_spend["schema_version"], 1)
        self.assertEqual(r_spend["confirmation_source"], "direct_user_confirmation")
        self.assertEqual(r_spend["evidence_mode"], "personal_tab_observations")
        self.assertNotIn("frame_digest", r_spend)
        self.assertIs(r_spend["confirmed_action"], True)
        self.assertEqual(r_spend["action_observation_id"], fx["act_spend"]["action_observation_id"])
        self.assertEqual(r_spend["recording_session_hash"], fx["obs1"]["session_hash"])
        self.assertEqual(r_spend["action_frame_digest"], fx["spend_digest"])
        self.assertNotEqual(r_spend["action_frame_digest"], fx["obs2"]["frame_digest"])

        self.assertNotIn("frame_digest", r_gain)
        self.assertIs(r_gain["confirmed_action"], True)
        self.assertEqual(r_gain["action_observation_id"], fx["act_gain"]["action_observation_id"])
        self.assertEqual(r_gain["recording_session_hash"], fx["obs2"]["session_hash"])
        self.assertEqual(r_gain["action_frame_digest"], fx["gain_digest"])

        ui_sidecar = json.loads((self.root / er.UI_ECONOMY_WEIGHTS_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(
            ui_sidecar["points_by_digest"],
            {
                fx["spend_digest"]: -3000,
                fx["gain_digest"]: 2000,
            },
        )
        self.assertEqual(ui_sidecar["total_points"], -1000)

        session_sidecar = json.loads((self.root / er.ECONOMY_WEIGHTS_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(session_sidecar["points_by_digest"], {})
        self.assertEqual(session_sidecar["total_points"], 0)

        self.assertEqual((self.root / "exalted_user_baseline.json").read_bytes(), baseline_before)
        self.assertEqual((self.root / er.EVIDENCE_FILENAME).read_bytes(), evidence_before)
        self.assertEqual((self.root / eal.ACTION_REFS_FILENAME).read_bytes(), refs_before)
        self.overlay.play_chat.send.assert_not_called()

        is_err, after_pre_text = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertFalse(is_err, after_pre_text)
        self.assertEqual(json.loads(after_pre_text)["observations"], [])

        is_err, replay_text = self._call_mcp_ipc("confirm_exalted_change", self._valid_spend_args(fx))
        self.assertTrue(is_err, replay_text)

    def test_rejects_without_preflight_wrong_ids_and_disk_mutation_after_preflight(self):
        fx = self._seed_standard_scenario()

        is_err, _ = self._call_mcp_ipc("confirm_exalted_change", self._valid_spend_args(fx))
        self.assertTrue(is_err)
        self.assertFalse((self.root / ec.CONFIRMATIONS_FILENAME).exists())

        is_err, _ = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertFalse(is_err)

        wrong_action = self._valid_spend_args(fx, action_observation_id=fx["act_gain"]["action_observation_id"])
        is_err, _ = self._call_mcp_ipc("confirm_exalted_change", wrong_action)
        self.assertTrue(is_err)

        fx["spend_jpg"].write_bytes(_make_jpeg_bytes(99))
        is_err, _ = self._call_mcp_ipc("confirm_exalted_change", self._valid_spend_args(fx))
        self.assertTrue(is_err)
        self.assertFalse((self.root / ec.CONFIRMATIONS_FILENAME).exists())

    def test_rejects_no_action_orphan_jpeg_corrupt_jpeg_and_observation_context(self):
        fx = self._seed_standard_scenario()

        (self.root / eal.ACTION_REFS_FILENAME).unlink()
        is_err, text = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertFalse(is_err)
        self.assertEqual(json.loads(text)["observations"], [])
        is_err, _ = self._call_mcp_ipc("confirm_exalted_change", self._valid_spend_args(fx))
        self.assertTrue(is_err)

        _, orphan_digest, orphan_row_digest = self._add_ui_action_frame(
            folder_name="u_orphan",
            frame_filename="00000001.jpg",
            seed=55,
            recording_t=8.0,
            context=["inventory", "stash"],
            write_manifest=False,
        )
        orphan_ref = eal.build_action_ref(
            recording_session_hash=fx["obs1"]["session_hash"],
            action_frame_digest=orphan_digest,
            recording_t=8.0,
            captured_at=fx["obs2"]["time"],
            dataset="ui_recordings",
            folder="u_orphan",
            frame="frames/00000001.jpg",
            manifest_row_digest=orphan_row_digest,
            action_kind="panel_click",
            context=["inventory", "stash"],
            observation_id=fx["obs2"]["observation_id"],
        )
        _write_jsonl(self.root / eal.ACTION_REFS_FILENAME, [orphan_ref])
        is_err, text = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertFalse(is_err)
        self.assertEqual(json.loads(text)["observations"], [])

        _, corrupt_digest, corrupt_row_digest = self._add_ui_action_frame(
            folder_name="u_corrupt",
            frame_filename="00000001.jpg",
            seed=66,
            recording_t=8.0,
            context=["inventory", "stash"],
            write_manifest=True,
            corrupt_jpeg=True,
        )
        corrupt_ref = eal.build_action_ref(
            recording_session_hash=fx["obs1"]["session_hash"],
            action_frame_digest=corrupt_digest,
            recording_t=8.0,
            captured_at=fx["obs2"]["time"],
            dataset="ui_recordings",
            folder="u_corrupt",
            frame="frames/00000001.jpg",
            manifest_row_digest=corrupt_row_digest,
            action_kind="panel_click",
            context=["inventory", "stash"],
            observation_id=fx["obs2"]["observation_id"],
        )
        _write_jsonl(self.root / eal.ACTION_REFS_FILENAME, [corrupt_ref])
        is_err, text = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertFalse(is_err)
        self.assertEqual(json.loads(text)["observations"], [])

        _, obs_ctx_digest, obs_ctx_row_digest = self._add_ui_action_frame(
            folder_name="u_obsctx",
            frame_filename="00000001.jpg",
            seed=77,
            recording_t=8.0,
            context=["observation"],
            write_manifest=True,
        )
        obs_ctx_ref = {
            **fx["act_spend"],
            "action_observation_id": _hex32("act-obsctx"),
            "action_frame_digest": obs_ctx_digest,
            "folder": "u_obsctx",
            "manifest_row_digest": obs_ctx_row_digest,
            "context": "observation",
        }
        _write_jsonl(self.root / eal.ACTION_REFS_FILENAME, [obs_ctx_ref])
        is_err, _ = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertTrue(is_err)

    def test_rejects_mismatched_account_league_balances_time_withdrawal_redeposit_and_forbidden_provenance(self):
        fx = self._seed_standard_scenario()
        is_err, _ = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertFalse(is_err)

        bad_cases = [
            self._valid_spend_args(fx, account_id="other_acct"),
            self._valid_spend_args(fx, league="Standard"),
            self._valid_spend_args(fx, balance_before=99, verified_amount=2),
            self._valid_spend_args(fx, balance_after=96, verified_amount=4),
            self._valid_spend_args(fx, direction="gain", balance_before=100, balance_after=97, verified_amount=3),
            self._valid_spend_args(fx, confirmed_at=(fx["base_dt"] + timedelta(minutes=5)).isoformat()),
            self._valid_spend_args(fx, confirmed_at=(fx["base_dt"] + timedelta(days=3)).isoformat()),
            self._valid_spend_args(fx, source_provenance={"provenance_id": "p-bad", "kind": "withdrawal"}),
            self._valid_spend_args(
                fx,
                final_evidence={
                    **self._valid_spend_args(fx)["final_evidence"],
                    "is_withdrawal": True,
                },
            ),
            self._valid_spend_args(
                fx,
                final_evidence={
                    **self._valid_spend_args(fx)["final_evidence"],
                    "finalized": False,
                },
            ),
            self._valid_spend_args(
                fx,
                final_evidence={
                    **self._valid_spend_args(fx)["final_evidence"],
                    "consumed": False,
                },
            ),
            self._valid_gain_args(
                fx,
                final_evidence={
                    **self._valid_gain_args(fx)["final_evidence"],
                    "is_redeposit": True,
                },
            ),
            self._valid_gain_args(
                fx,
                final_evidence={
                    **self._valid_gain_args(fx)["final_evidence"],
                    "from_own_stash": True,
                },
            ),
        ]
        for case in bad_cases:
            is_err, _ = self._call_mcp_ipc("confirm_exalted_change", case)
            self.assertTrue(is_err, case)
        self.assertFalse((self.root / ec.CONFIRMATIONS_FILENAME).exists())

    def test_denies_during_practice_learning_and_recording_while_preserving_stop_controls(self):
        fx = self._seed_standard_scenario()
        is_err, _ = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertFalse(is_err)

        self.page._recording = True
        try:
            is_err, _ = self._call_mcp_ipc("confirm_exalted_change", self._valid_spend_args(fx))
            self.assertTrue(is_err)
            self.assertTrue(self.page._recording)
        finally:
            self.page._recording = False

        train_entered = threading.Event()
        train_release = threading.Event()
        self.bridge.train_vision.side_effect = lambda root, cancel, emit, **kw: (
            train_entered.set() or (train_release.wait(2) and "학습 중지")
        )
        self.page.vision_train.click()
        self.assertTrue(train_entered.wait(2))
        is_err, _ = self._call_mcp_ipc("confirm_exalted_change", self._valid_spend_args(fx))
        self.assertTrue(is_err)
        self.assertTrue(self.page.is_training())
        self.assertFalse(self.page._cancel.is_set())
        train_release.set()
        self._finish_worker()

        practice_entered = threading.Event()
        seen_reason = []

        def fake_practice(root, cancel, emit, **kw):
            practice_entered.set()
            cancel.wait(2)
            seen_reason.append(getattr(cancel, "_vision_cancel_reason", None))
            return "정지"

        self.session.run.side_effect = fake_practice
        sha = hashlib.sha256(b"candidate-model").hexdigest()
        start_res = self.page.start_vision_practice_mcp(
            {"confirmed": True, "model_sha256": sha, "request_id": "req-1", "issued_at": time.time()}
        )
        self.assertNotIn("error", start_res)
        self.assertTrue(practice_entered.wait(2))

        is_err, _ = self._call_mcp_ipc("confirm_exalted_change", self._valid_spend_args(fx))
        self.assertTrue(is_err)
        self.assertTrue(self.page.is_playing())
        self.assertFalse(self.page._cancel.is_set())

        self.page.eventFilter(
            self.page,
            QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier),
        )
        self._finish_worker()
        self.assertEqual(seen_reason, ["escape"])
        self.assertFalse((self.root / ec.CONFIRMATIONS_FILENAME).exists())

    def test_fails_closed_when_isolated_evaluate_evidence_rejects(self):
        fx = self._seed_standard_scenario()
        is_err, _ = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertFalse(is_err)

        with patch.object(
            er,
            "evaluate_evidence",
            return_value={
                "version": 1,
                "points_per_exalted": 1000,
                "points_by_digest": {},
                "total_points": 0,
            },
        ):
            is_err, _ = self._call_mcp_ipc("confirm_exalted_change", self._valid_spend_args(fx))
            self.assertTrue(is_err)
            self.assertFalse((self.root / ec.CONFIRMATIONS_FILENAME).exists())

    def test_sessions_dataset_action_updates_session_sidecar_and_rejects_expired_preflight_duplicates_and_ipc_bypass(self):
        tz = timezone(timedelta(hours=9))
        base_dt = datetime(2026, 12, 23, 10, 0, 0, tzinfo=tz)
        _write_baseline(self.root, reported_count=50, recorded_at=base_dt.isoformat(), account="acct1", league="Dawn")
        obs1 = _obs_record(
            "sess-obs-50",
            seq=2,
            recording_t=2.0,
            timestamp=1798000100.0,
            iso_time=(base_dt + timedelta(minutes=5)).isoformat(),
            exalted_count=50,
            session_label="sess-rec-1",
        )
        loot_obs = _obs_record(
            "sess-loot-1",
            seq=3,
            recording_t=4.0,
            timestamp=1798000102.0,
            iso_time=(base_dt + timedelta(minutes=6)).isoformat(),
            exalted_count=None,
            session_label="sess-rec-1",
            tab_label=None,
            event="loot_label_observation",
            stash_kind="none",
            tab_kind="none",
            loot_category="currency",
            corroborated=False,
            corroboration_frames=0,
            gear_unchanged=None,
            insufficiency=["ground_label_only", "pickup_unconfirmed", "settlement_unconfirmed"],
        )
        obs2 = _obs_record(
            "sess-obs-51",
            seq=4,
            recording_t=6.0,
            timestamp=1798000104.0,
            iso_time=(base_dt + timedelta(minutes=7)).isoformat(),
            exalted_count=51,
            session_label="sess-rec-1",
        )
        _write_jsonl(self.root / er.EVIDENCE_FILENAME, [obs1, loot_obs, obs2])

        sess_folder = self.root / "sessions" / "s1"
        (sess_folder / "frames").mkdir(parents=True, exist_ok=True)
        raw_jpg = _make_jpeg_bytes(41)
        (sess_folder / "frames" / "frame_00000001.jpg").write_bytes(raw_jpg)
        jpg_digest = hashlib.sha256(raw_jpg).hexdigest()
        manifest_row = {
            "segment": 0,
            "frame": "frames/frame_00000001.jpg",
            "t": 4.0,
            "actions": ["mouse_left"],
            "cursor": [0.5, 0.5],
        }
        (sess_folder / "manifest.jsonl").write_text(
            json.dumps(manifest_row, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        act_ref = eal.build_action_ref(
            recording_session_hash=obs1["session_hash"],
            action_frame_digest=jpg_digest,
            recording_t=4.0,
            captured_at=loot_obs["time"],
            dataset="sessions",
            folder="s1",
            frame="frames/frame_00000001.jpg",
            manifest_row_digest=eal.manifest_row_digest(manifest_row),
            action_kind="loot_click",
            context="loot_click",
            observation_id=loot_obs["observation_id"],
        )
        _write_jsonl(self.root / eal.ACTION_REFS_FILENAME, [act_ref])

        is_err, pre_text = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertFalse(is_err, pre_text)
        pending = json.loads(pre_text)["observations"]
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["action_observation_id"], act_ref["action_observation_id"])

        gain_args = {
            "user_confirmed": True,
            "permission_granted": True,
            "user_consent_statement": "세션 드롭 1엑잘 획득을 직접 확인해 확정합니다.",
            "before_observation_id": obs1["observation_id"],
            "after_observation_id": obs2["observation_id"],
            "action_observation_id": act_ref["action_observation_id"],
            "league": "Dawn",
            "account_id": "acct1",
            "character_id": "ranger_a",
            "currency_name": "Exalted Orb",
            "direction": "gain",
            "balance_before": 50,
            "balance_after": 51,
            "verified_amount": 1,
            "event_id": "sess-ev-1",
            "transaction_id": "sess-tx-1",
            "confirmed_at": (base_dt + timedelta(minutes=7, seconds=30)).isoformat(),
            "source_provenance": {
                "provenance_id": "sess-prov-1",
                "kind": "monster_drop",
            },
            "final_evidence": {
                "evidence_id": "sess-fe-1",
                "evidence_kind": "earned_drop_receipt",
                "finalized": True,
                "is_redeposit": False,
                "from_own_stash": False,
                "from_other_character": False,
                "is_internal_transfer": False,
                "is_cross_character": False,
                "is_exchange_loop": False,
                "is_preexisting": False,
                "is_resale": False,
                "is_recirculation": False,
                "reversible": False,
            },
        }

        direct_bypass = self.overlay._handle_play_command(
            "confirm_exalted_change",
            {**gain_args, "frame_digest": jpg_digest},
        )
        self.assertIn("error", direct_bypass)

        controller = self.overlay._economy_confirm_controller
        for entry in controller._preflight.values():
            entry["presented_at"] -= 9999.0
        is_err, _ = self._call_mcp_ipc("confirm_exalted_change", gain_args)
        self.assertTrue(is_err)

        is_err, _ = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertFalse(is_err)
        is_err, ok_text = self._call_mcp_ipc("confirm_exalted_change", gain_args)
        self.assertFalse(is_err, ok_text)
        ok_res = json.loads(ok_text)
        self.assertEqual(ok_res["points_delta"], 1000)
        self.assertEqual(ok_res["session_total_points"], 1000)
        self.assertEqual(ok_res["ui_total_points"], 0)
        self.assertEqual(ok_res["total_points"], 1000)

        session_sidecar = json.loads((self.root / er.ECONOMY_WEIGHTS_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(session_sidecar["points_by_digest"], {jpg_digest: 1000})
        self.assertFalse((self.root / er.UI_ECONOMY_WEIGHTS_FILENAME).exists())

    def test_rejects_heldout_exam_action_frame_and_mismatched_session_or_tab(self):
        fx = self._seed_standard_scenario()

        frozen_dir = self.root / "frozen_exam"
        frozen_dir.mkdir(parents=True, exist_ok=True)
        (frozen_dir / "index.json").write_text(
            json.dumps({"exam_recordings": ["u1"], "excluded_image_hashes": [fx["spend_digest"]]}),
            encoding="utf-8",
        )
        is_err, text = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertFalse(is_err, text)
        self.assertEqual(json.loads(text)["observations"], [])

        (frozen_dir / "index.json").unlink()
        frozen_dir.rmdir()

        bad_tab_obs = _obs_record(
            "obs-badtab",
            seq=4,
            recording_t=8.0,
            timestamp=1798000006.0,
            iso_time=fx["obs2"]["time"],
            exalted_count=97,
            tab_label="currency-tab-DIFFERENT",
        )
        _write_jsonl(self.root / er.EVIDENCE_FILENAME, [fx["obs1"], bad_tab_obs])
        is_err, text = self._call_mcp_ipc("get_pending_exalted_observations")
        self.assertFalse(is_err, text)
        self.assertEqual(json.loads(text)["observations"], [])

    def test_version_json_bumped_to_1_1_223(self):
        version_path = Path(__file__).resolve().parents[1] / "version.json"
        data = json.loads(version_path.read_text(encoding="utf-8"))
        self.assertIsInstance(data.get("version"), str)
        raw_parts = data["version"].strip().split(".")
        self.assertEqual(len(raw_parts), 3)
        self.assertTrue(all(part.isascii() and part.isdigit() for part in raw_parts))
        version_parts = tuple(int(part) for part in raw_parts)
        self.assertGreaterEqual(version_parts, (1, 1, 223))
        self.assertIsInstance(data.get("release_notes"), str)
        self.assertTrue(data["release_notes"].strip())
        for name in (
            "get_pending_exalted_observations",
            "confirm_exalted_change",
        ):
            self.assertIn(name, mcp_server.PLAY_TOOLS)
            self.assertTrue(str(mcp_server.PLAY_TOOLS[name]).strip())


if __name__ == "__main__":
    unittest.main()
