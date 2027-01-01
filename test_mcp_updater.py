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
                "configure_wasd", "get_input_settings",
                "record_stash_demo", "record_device_demo", "record_hub_move", "get_stash_demo_status",
                "get_vision_practice_status", "start_vision_practice", "stop_vision_practice",
                "get_learning_status", "stop_learning", "get_recording_status", "start_recording", "stop_recording", "review_guide_policy",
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


def test_foreground_frame_comes_from_guide_and_must_be_current(tmp_path, monkeypatch):
    import base64
    import time
    from play_runtime import guide_control
    server = Poe2GuideMCPServer(base_dir=tmp_path)
    image = dict(type="image", mimeType="image/jpeg", data=base64.b64encode(b"\xff\xd8abc\xff\xd9").decode())
    response = dict(image=image, captured_at=time.time())
    seen = []
    def request(folder, action):
        seen.append(action)
        return response
    monkeypatch.setattr(guide_control, "request", request)
    def call(**args):
        return server.handle_request(dict(id=1, method="tools/call", params=dict(name="get_play_screenshot", arguments=args)))["result"]
    assert call()["content"] == [image]
    assert call(path="screen.jpg")["isError"]
    assert seen == ["get_play_screenshot"]
    for age in (7., -5., float("nan")):
        response["captured_at"] = time.time() - age
        assert call()["isError"]
    response["captured_at"] = time.time()
    response["image"] = dict(image, data="notajpeg")
    assert call()["isError"]


def test_wasd_options_are_confirmed_and_never_take_coordinates(tmp_path, monkeypatch):
    from play_runtime import guide_control
    server = Poe2GuideMCPServer(base_dir=tmp_path)
    def call(**args):
        return server.handle_request(dict(id=1, method="tools/call", params=dict(name="configure_wasd", arguments=args)))["result"]
    sent = []
    monkeypatch.setattr(guide_control, "request", lambda base, action, args: sent.append(args) or {"accepted": True})
    for args in ({}, {"step":"open"}, {"step":"open","confirmed":1}, {"confirmed":True,"step":"click"},
                 {"step":"input","confirmed":True,"x":600}, {"step":"open","confirmed":True,"key":"X"}):
        assert call(**args)["isError"]
    assert not sent
    assert not call(confirmed=True,step="open")["isError"]
    assert set(sent[0]) == {"confirmed","step","issued_at","request_id"}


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


def test_urlopen_falls_back_to_verified_certifi_context_only_on_ssl_verify_error(tmp_path, monkeypatch):
    import io
    import ssl
    import urllib.request
    import pytest
    import updater

    fake_ca = tmp_path / "cacert.pem"
    fake_ca.write_text("DUMMY", encoding="utf-8")
    monkeypatch.setattr(updater, "_certifi_cafile", lambda: str(fake_ca), raising=False)

    created_contexts = []

    def fake_create_ctx(*, cafile=None):
        assert cafile == str(fake_ca)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = True
        ctx.verify_mode = ssl.CERT_REQUIRED
        created_contexts.append(ctx)
        return ctx

    monkeypatch.setattr(ssl, "create_default_context", fake_create_ctx)

    class FakeResp:
        def __init__(self, body: bytes, final_url: str = "https://github.com/r/releases/tag/v1.1.454"):
            self._buf = io.BytesIO(body)
            self._url = final_url
            self.headers = {"Content-Length": str(len(body))}

        def read(self, size: int = -1) -> bytes:
            return self._buf.read(size)

        def geturl(self) -> str:
            return self._url

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    sha_hex = "a" * 64
    calls = []
    fail_on_certifi = [False]
    non_ssl_error = [False]

    def fake_urlopen(req, timeout=None, context=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        calls.append((url, context))
        if non_ssl_error[0]:
            raise urllib.error.URLError("offline")
        if context is None:
            err = ssl.SSLCertVerificationError(1, "certificate verify failed: certificate has expired")
            raise urllib.error.URLError(err)
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname is True
        if fail_on_certifi[0]:
            err = ssl.SSLCertVerificationError(1, "certificate verify failed: self-signed certificate")
            raise urllib.error.URLError(err)
        if url.endswith("/releases/latest") and "api.github.com" in url:
            payload = json.dumps({
                "tag_name": "v1.1.454",
                "body": "notes",
                "html_url": "https://github.com/chdnl0420-svg/poe2-overlay-guide/releases/tag/v1.1.454",
                "assets": [
                    {"name": "payload.zip", "browser_download_url": "https://example.test/payload.zip"},
                    {"name": "payload.zip.sha256", "browser_download_url": "https://example.test/payload.zip.sha256"},
                ],
            }).encode("utf-8")
            return FakeResp(payload)
        if url.endswith(".sha256"):
            return FakeResp(f"{sha_hex}  payload.zip\n".encode("utf-8"))
        return FakeResp(b"ZIPDATA")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    info = updater.check_for_update("1.1.453", "chdnl0420-svg/poe2-overlay-guide")
    assert info.has_update is True
    assert info.latest_version == "1.1.454"
    assert info.fast_download_url == "https://example.test/payload.zip"
    assert len(calls) == 2 and calls[0][1] is None and calls[1][1] is not None

    got_sha = updater.fetch_expected_sha256("https://example.test/payload.zip.sha256")
    assert got_sha == sha_hex

    dest = tmp_path / "dl" / "payload.zip"
    updater.download_installer("https://example.test/payload.zip", dest)
    assert dest.read_bytes() == b"ZIPDATA"

    fail_on_certifi[0] = True
    with pytest.raises(urllib.error.URLError):
        updater.fetch_expected_sha256("https://example.test/payload.zip.sha256")
    with pytest.raises(urllib.error.URLError):
        updater.download_installer("https://example.test/payload.zip", dest)
    blocked_info = updater.check_for_update("1.1.453", "chdnl0420-svg/poe2-overlay-guide")
    assert blocked_info.has_update is False and blocked_info.download_url == ""

    calls.clear()
    fail_on_certifi[0] = False
    non_ssl_error[0] = True
    with pytest.raises(urllib.error.URLError):
        updater.fetch_expected_sha256("https://example.test/payload.zip.sha256")
    assert len(calls) == 1

    assert all(ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname is True for ctx in created_contexts)


def test_build_release_dry_run_bundles_certifi_in_both_overlay_and_mcp(capsys):
    import importlib.util
    import build_release

    assert importlib.util.find_spec("certifi") is not None
    rc = build_release.main(["--dry-run", "--fast"])
    assert rc == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[CMD] ")]
    overlay_cmds = [line for line in lines if "--name Poe2GuideOverlay" in line]
    mcp_cmds = [line for line in lines if "--name Poe2GuideMCP" in line]
    assert len(overlay_cmds) == 1 and len(mcp_cmds) == 1
    for cmd_line in (overlay_cmds[0], mcp_cmds[0]):
        assert "--hidden-import certifi" in cmd_line
        assert "--collect-data certifi" in cmd_line

