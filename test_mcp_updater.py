"""mcp_server.py 및 updater.py 통합 단위 테스트."""

from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
from pathlib import Path

from mcp_server import Poe2GuideMCPServer, register_mcp_config
from trade_price import PriceQuote, TradePriceClient
from updater import check_for_update, load_version_config, parse_semver


SAMPLE_KO_BOW = """아이템 종류: 활
희귀도: 희귀
서리의 송곳니
전문 이중시위 활
--------
요구 사항:
레벨: 62
--------
아이템 레벨: 75
--------
화살 1개 추가 발사
물리 피해 145% 증가
냉기 피해 42~85 추가
공격 속도 16% 증가
치명타 확률 2.5% 증가
"""


class FakeTradeClient(TradePriceClient):
    def lookup(self, item_name: str, rarity: str = "", item_class: str = "", slot_key: str = "") -> PriceQuote:
        if "헤드헌터" in item_name or "Headhunter" in item_name:
            return PriceQuote(
                found=True,
                summary="약 230 디바인 (≈ 29,900 엑잘)",
                divine_value=230.0,
                exalt_value=29900.0,
                source="poe2scout 모의",
                trade_url="https://www.pathofexile.com/trade2/search/poe2/Conquerors%20of%20Wraeclast",
                league="Conquerors of Wraeclast",
            )
        return PriceQuote(
            found=False,
            summary="레어 추정 / 공식 거래소에서 유사 옵션 확인",
            divine_value=None,
            exalt_value=None,
            source="공식 거래소 링크",
            trade_url="https://www.pathofexile.com/trade2/search/poe2/Conquerors%20of%20Wraeclast",
            league="Conquerors of Wraeclast",
        )


class TestMCPServer(unittest.TestCase):
    def setUp(self) -> None:
        self.base_dir = Path(__file__).resolve().parent
        self.server = Poe2GuideMCPServer(base_dir=self.base_dir, trade_client=FakeTradeClient())

    def test_initialize_and_tools_list(self):
        init_resp = self.server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(init_resp)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "poe2-guide")
        self.assertIn("tools", init_resp["result"]["capabilities"])

        # Notification returns None
        notif = self.server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertIsNone(notif)

        list_resp = self.server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {
                "get_build_status",
                "get_passive_plan",
                "evaluate_item",
                "lookup_trade_price",
                "send_tutorial_command",
                "calculate_build_metrics",
                "get_play_status", "get_play_log", "get_play_screenshot",
                "get_vision_practice_status", "start_vision_practice", "stop_vision_practice",
                "get_learning_status", "stop_learning", "get_recording_status", "start_recording", "stop_recording",
                "get_pending_exalted_observations", "confirm_exalted_change",
                "check_update", "update_guide",
            },
        )

    def test_get_passive_plan_stage2_respec(self):
        resp = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "get_passive_plan", "arguments": {"level": 35}},
            }
        )
        self.assertFalse(resp["result"]["isError"])
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(payload["stage_id"], "stage2_act3_iceshot_swap")
        self.assertTrue(len(payload["take_next"]) > 0)
        self.assertTrue(len(payload["respec_remove"]) > 0)
        self.assertTrue(len(payload["respec_add"]) > 0)

    def test_evaluate_item_and_lookup_trade_price(self):
        resp = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "evaluate_item",
                    "arguments": {"item_text": SAMPLE_KO_BOW, "level": 75},
                },
            }
        )
        self.assertFalse(resp["result"]["isError"])
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertTrue(payload["is_poe_item"])
        self.assertEqual(payload["slot_key"], "bow")
        self.assertIn(payload["grade"], ("S", "A", "B"))
        self.assertIn("price", payload)

        price_resp = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "lookup_trade_price",
                    "arguments": {"item_name": "헤드헌터", "rarity": "고유"},
                },
            }
        )
        price_payload = json.loads(price_resp["result"]["content"][0]["text"])
        self.assertTrue(price_payload["found"])
        self.assertEqual(price_payload["divine_value"], 230.0)

    def test_get_build_status(self):
        resp = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "get_build_status", "arguments": {}},
            }
        )
        self.assertFalse(resp["result"]["isError"])
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertIn("build_name", payload)
        self.assertIn("app_version", payload)

    def test_send_tutorial_command_writes_queue_in_temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            srv = Poe2GuideMCPServer(base_dir=tmp_path, trade_client=FakeTradeClient())
            resp = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {
                        "name": "send_tutorial_command",
                        "arguments": {"title": "Lv.31 아이스샷 전환!", "body": "번개 노드를 빼고 깊은 동결로 리스펙하세요."},
                    },
                }
            )
            self.assertFalse(resp["result"]["isError"])
            payload = json.loads(resp["result"]["content"][0]["text"])
            self.assertTrue(payload["queued"])
            queue_file = tmp_path / "mcp_commands.json"
            self.assertTrue(queue_file.exists())
            saved = json.loads(queue_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["commands"][-1]["title"], "Lv.31 아이스샷 전환!")

    def test_register_mcp_config_preserves_existing_and_creates_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "mcp_config.json"
            cfg_file.write_text(
                json.dumps({"mcpServers": {"existing-tool": {"command": "node", "args": ["a.js"]}}, "theme": "dark"}),
                encoding="utf-8",
            )
            res = register_mcp_config("antigravity", config_path_override=cfg_file)
            self.assertEqual(len(res), 1)
            self.assertTrue(Path(res[0]["backup_path"]).exists())
            merged = json.loads(cfg_file.read_text(encoding="utf-8"))
            self.assertEqual(merged["theme"], "dark")
            self.assertIn("existing-tool", merged["mcpServers"])
            self.assertIn("poe2-guide", merged["mcpServers"])


class TestUpdater(unittest.TestCase):
    def test_parse_semver_and_version_config(self):
        self.assertGreater(parse_semver("v1.0.1"), parse_semver("1.0.0"))
        self.assertGreater(parse_semver("1.2.0"), parse_semver("1.1.9"))
        self.assertEqual(parse_semver("v1.0.0"), parse_semver("1.0.0"))
        cfg = load_version_config(Path(__file__).resolve().parent)
        self.assertGreaterEqual(parse_semver(cfg["version"]), (1, 0, 1))
        self.assertEqual(cfg["installer_asset_name"], "Poe2GuideSetup.exe")

    def test_check_for_update_mock_release(self):
        def fake_fetch(url: str, timeout: float):
            return {
                "tag_name": "v1.1.0",
                "body": "아이스샷 1.0 패시브 오버레이 개선",
                "html_url": "https://github.com/chdnl0420-svg/poe2-overlay-guide/releases/tag/v1.1.0",
                "assets": [
                    {
                        "name": "Poe2GuideSetup.exe",
                        "browser_download_url": "https://github.com/chdnl0420-svg/poe2-overlay-guide/releases/download/v1.1.0/Poe2GuideSetup.exe",
                    }
                ],
            }

        info = check_for_update("1.0.0", "chdnl0420-svg/poe2-overlay-guide", fetcher=fake_fetch)
        self.assertTrue(info.has_update)
        self.assertEqual(info.latest_version, "1.1.0")
        self.assertTrue(info.download_url.endswith("Poe2GuideSetup.exe"))
        self.assertIn("오버레이 개선", info.release_notes)

        info_same = check_for_update("1.1.0", "chdnl0420-svg/poe2-overlay-guide", fetcher=fake_fetch)
        self.assertFalse(info_same.has_update)

    def test_check_for_update_403_uses_web_redirect_fallback(self):
        def rate_limited_api(url: str, timeout: float):
            raise urllib.error.HTTPError(url, 403, "rate limit exceeded", hdrs=None, fp=None)

        def fake_redirect(url: str, timeout: float) -> str:
            return "https://github.com/chdnl0420-svg/poe2-overlay-guide/releases/tag/v1.0.2"

        info = check_for_update(
            "1.0.1",
            "chdnl0420-svg/poe2-overlay-guide",
            fetcher=rate_limited_api,
            redirect_fetcher=fake_redirect,
        )
        self.assertTrue(info.has_update)
        self.assertEqual(info.latest_version, "1.0.2")
        self.assertEqual(
            info.download_url,
            "https://github.com/chdnl0420-svg/poe2-overlay-guide/releases/download/v1.0.2/Poe2GuideSetup.exe",
        )
        self.assertEqual(
            info.html_url,
            "https://github.com/chdnl0420-svg/poe2-overlay-guide/releases/tag/v1.0.2",
        )

    def test_check_for_update_offline_fallback(self):
        def broken_fetch(url: str, timeout: float):
            raise urllib.error.URLError("offline")

        info = check_for_update(
            "1.0.0",
            "chdnl0420-svg/poe2-overlay-guide",
            fetcher=broken_fetch,
            redirect_fetcher=broken_fetch,
        )
        self.assertFalse(info.has_update)
        self.assertEqual(info.current_version, "1.0.0")
        self.assertEqual(info.download_url, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)

def test_codex_reads_only_public_play_status_and_recent_log(tmp_path, monkeypatch):
    from play_runtime import state
    monkeypatch.setattr(state, "ROOT", tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    server = Poe2GuideMCPServer(base_dir=tmp_path)
    def call(name, **args):
        return server.handle_request(dict(id=7, method="tools/call", params=dict(name=name, arguments=args)))["result"]
    (tmp_path/"vision_session_status.json").write_text(json.dumps(dict(active=True, pure_vision_ai=True,
        zone="습지", frames=65, deaths=0, token="secret", apiKey="secret")))
    (tmp_path/"agent.jsonl").write_text('{"event":"hold"}\n{"event":"input"}\n', encoding="utf-8")
    status = call("get_play_status")
    assert not status["isError"] and "secret" not in str(status)
    payload = json.loads(status["content"][0]["text"])
    assert payload["running"] is True and payload["pureVisionAi"] is True and payload["frames"] == 65
    rows = json.loads(call("get_play_log", source="agent", limit=1)["content"][0]["text"])
    assert rows == [{"event":"input"}]
    assert call("get_play_log", source="../user_state")["isError"]
    assert call("get_play_log", limit=50000)["isError"]
    assert call("get_play_screenshot")["isError"]
    assert "error" in server.handle_request(dict(id=8, method="tools/call", params=dict(name="removed_legacy_cmd", arguments=dict(command="anything"))))


def test_play_status_reads_live_session_metrics_in_one_snapshot(tmp_path,monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA",str(tmp_path))
    root=tmp_path/"Poe2Guide"/"training"
    root.mkdir(parents=True)
    server=Poe2GuideMCPServer(base_dir=tmp_path)
    status=dict(running=True,state="running",stage="running",mode="practice",inputs=dict(frames=777),
                updated_at="2026-12-28T00:31:48+09:00",score_policy=dict(instance="HideoutShrine:1",
                action="move_down",device_tier=1,deaths=6,cleared=2,returned=1,cycles=1,updates=42585,secret="hidden"))
    file=root/"vision_session_status.json"
    file.write_text(json.dumps(status),encoding="utf8")
    out=server._play_status()
    assert out["running"] and out["frames"]==777 and out["deaths"]==6
    assert out["currentZone"]=="HideoutShrine:1" and out["updatedAt"]==status["updated_at"]
    assert out["expedition"]["cycles"]==1 and out["expedition"]["updates"]==42585
    assert "hidden" not in str(out)
    file.write_text(json.dumps(dict(status,running=False,state="stopped")),encoding="utf8")
    stopped=server._play_status()
    assert stopped["stage"]=="stopped" and not stopped["running"]


def test_codex_controls_are_acknowledged_once_and_stale_commands_are_discarded(tmp_path):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from play_runtime import guide_control
    called = []
    def handle(action):
        called.append(action)
        return {"state": "checking"}
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(guide_control.request, tmp_path, "update_guide")
        for _ in range(100):
            guide_control.dispatch(tmp_path, handle)
            if job.done():
                break
            time.sleep(.02)
        assert job.result()["state"] == "checking"
    guide_control.dispatch(tmp_path, handle)
    assert called == ["update_guide"]
    assert not list(tmp_path.rglob("*.request"))
    assert not list(tmp_path.rglob("*.reply"))


def test_control_does_not_replay_expired_requests_or_accept_an_arbitrary_command(tmp_path):
    from play_runtime import guide_control
    import time
    folder = tmp_path / "mcp_control"
    folder.mkdir()
    for name, data in [("old", {"action": "update_guide", "expires": time.time()-10}),
                       ("bad", {"action": "arbitrary", "expires": time.time()+3})]:
        (folder / (name + ".request")).write_text(json.dumps(data))
    called = []
    guide_control.dispatch(tmp_path, called.append)
    assert not called and not list(folder.iterdir())
    with unittest.TestCase().assertRaises(TimeoutError):
        guide_control.request(tmp_path, "update_guide", timeout=.01)
    guide_control.dispatch(tmp_path, called.append)
    assert not called


def test_gui_routes_mcp_controls_to_existing_handlers():
    from overlay_ui import Poe2OverlayWindow
    from types import SimpleNamespace
    from unittest.mock import Mock
    state = SimpleNamespace(_update_downloading=False, _quitting=False,
                            btn_check_update=Mock(), _start_update_check=Mock())
    invoke = lambda name: Poe2OverlayWindow._handle_play_command(state, name)
    assert "error" in invoke("removed_legacy_cmd")
    assert "error" in invoke("removed_legacy_stop")
    assert invoke("update_guide")["state"] == "checking"
    state._start_update_check.assert_called_once_with(silent=False)
    assert state._mcp_update_requested
    state._update_downloading = True
    assert invoke("update_guide")["state"] == "downloading"
    assert "error" in invoke("anything")


def test_automatic_update_checks_at_startup_and_every_five_minutes(monkeypatch):
    from unittest.mock import Mock
    from overlay_ui import Poe2OverlayWindow, QtCore, QtWidgets
    window = Mock(ai_nav_interval_sec=30)
    timer = Mock()
    monkeypatch.setattr(QtCore, "QTimer", timer)
    monkeypatch.setattr(QtWidgets, "QApplication", Mock())
    Poe2OverlayWindow._init_timers(window)
    assert timer.singleShot.call_args.args[0] == 3000
    assert window.update_timer.start.call_args.args == (300_000,)
    timer.singleShot.call_args.args[1]()
    window.update_timer.timeout.connect.call_args.args[0]()
    assert window._start_update_check.call_count == 2
    window._start_update_check.assert_called_with(silent=True)


def test_legacy_local_commands_are_rejected():
    from overlay_ui import Poe2OverlayWindow
    from types import SimpleNamespace
    owner = SimpleNamespace(_quitting=False)
    assert "error" in Poe2OverlayWindow._handle_play_command(owner, "send_local_task", {"message": "가방 정리"})
    assert "error" in Poe2OverlayWindow._handle_play_command(owner, "game_panel", {"action": "hold"})
