import json
from unittest.mock import Mock

import build_release
import mcp_server


def test_fast_overlay_performance(monkeypatch):
    run = Mock()
    monkeypatch.setattr(build_release, "_run", run)
    monkeypatch.setattr(build_release, "_optional_dubbing_packaging_flags", lambda: ([], []))
    build_release.build_overlay_exe(dry_run=True)
    cmd = run.call_args.args[0]
    assert "--clean" not in cmd
    for name in ("vision_performance_exam", "vision_performance_events", "learning_page"):
        assert ("--hidden-import", "play_runtime." + name) in zip(cmd, cmd[1:])
        if name != "learning_page":
            assert any(name + ".py" in arg and arg.endswith("play_runtime") for arg in cmd)


def test_status_passthrough(monkeypatch, tmp_path):
    cls = mcp_server.Poe2GuideMCPServer
    server = cls.__new__(cls)
    server.base_dir = tmp_path
    name = "get_vision_practice_status"
    payload = {"active": True, "performance_exam": {"version": 1, "axes": {
        "route_rl": {"score": None, "verdict": "insufficient"},
        "combat_rl": {"score": 75.5, "delta": -2.5},
    }}}
    expected = json.dumps(payload)
    request = Mock(return_value=payload)
    monkeypatch.setattr(mcp_server.guide_control, "request", request)
    result = server.handle_request({"id": 1, "method": "tools/call",
                                    "params": {"name": name, "arguments": {}}})["result"]
    request.assert_called_once_with(tmp_path, name)
    assert json.loads(result["content"][0]["text"]) == json.loads(expected)
    listing = server.handle_request({"id": 2, "method": "tools/list"})["result"]["tools"]
    assert "performance_exam" in next(t["description"] for t in listing if t["name"] == name)
