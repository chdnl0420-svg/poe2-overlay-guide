"""POE2 오버레이 가이드 내장 표준 JSON-RPC 2.0 stdio MCP 서버.

- 외부 패키지 없이 순수 Python 표준 라이브러리만 사용 (PyInstaller 번들 100% 호환)
- 제공 도구 5종:
  1. get_build_status
  2. get_passive_plan
  3. evaluate_item
  4. lookup_trade_price
  5. send_tutorial_command
- CLI 옵션: --register-mcp <antigravity|claude|all>
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from clipboard_eval import ItemClipboardEvaluator
from log_watcher import PoeLogParser, find_poe2_log_file, match_zone
from trade_price import TradePriceClient
from updater import get_app_base_dir, load_version_config

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "poe2-guide"
MAX_COMMAND_QUEUE = 20

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "get_build_status",
        "description": "현재 POE2 가이드 user_state.json과 최신 카카오 로그(KakaoClient.txt)를 읽어 마지막 진입 지역·레벨·체크된 패시브 요약 반환",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_passive_plan",
        "description": "지정 레벨에 맞는 데드아이 아이스샷 패시브 단계, 다음 찍을 노드, 리스펙 뺄/추가 노드, 전직·성유 팁 반환",
        "inputSchema": {
            "type": "object",
            "properties": {
                "level": {
                    "type": "integer",
                    "description": "캐릭터 현재 레벨 (1~100)",
                    "minimum": 1,
                    "maximum": 100,
                }
            },
            "required": ["level"],
            "additionalProperties": False,
        },
    },
    {
        "name": "evaluate_item",
        "description": "POE2 인게임 Ctrl+C 아이템 텍스트를 평가해 등급·레벨/패시브 맞춤 추천·실시간 거래소 시세 반환",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_text": {
                    "type": "string",
                    "description": "게임 내에서 Ctrl+C로 복사한 아이템 원문 텍스트",
                },
                "level": {
                    "type": "integer",
                    "description": "캐릭터 현재 레벨 (기본 1)",
                    "default": 1,
                    "minimum": 1,
                    "maximum": 100,
                },
            },
            "required": ["item_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "lookup_trade_price",
        "description": "아이템명(한글/영문)의 POE2 실시간 디바인/엑잘 시세 및 공식 거래소 검색 URL 반환",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_name": {
                    "type": "string",
                    "description": "아이템 이름 (예: 헤드헌터, 히리의 진노, 신성한 오브, Headhunter)",
                },
                "rarity": {
                    "type": "string",
                    "description": "희귀도 (기본 Unique / 고유 / 화폐 / 희귀)",
                    "default": "Unique",
                },
            },
            "required": ["item_name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "send_tutorial_command",
        "description": "오버레이 앱이 500ms 주기로 읽는 로컬 명령 큐(mcp_commands.json)에 게임 상단 튜토리얼 배너 표시 명령을 기록",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "배너 제목",
                },
                "body": {
                    "type": "string",
                    "description": "배너 안내 본문",
                },
            },
            "required": ["title", "body"],
            "additionalProperties": False,
        },
    },
]


class Poe2GuideMCPServer:
    """POE2 오버레이 가이드용 JSON-RPC 2.0 MCP 서버 구현체."""

    def __init__(
        self,
        base_dir: Optional[Path] = None,
        trade_client: Optional[TradePriceClient] = None,
    ) -> None:
        self.base_dir = Path(base_dir) if base_dir else get_app_base_dir()
        self.data_dir = self.base_dir / "data"
        self.version_cfg = load_version_config(self.base_dir)
        self.trade_client = trade_client or TradePriceClient(timeout=3.0)

        self._acts_data = self._load_json(self.data_dir / "acts_zones.json", {})
        self._passive_data = self._load_json(self.data_dir / "passive_progression.json", {})
        self._item_rules = self._load_json(self.data_dir / "item_eval_rules.json", {})
        self._evaluator = ItemClipboardEvaluator(self._item_rules)

    @staticmethod
    def _load_json(path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    def _read_tail_lines(self, path: Path, max_bytes: int = 131072) -> List[str]:
        if not path.exists() or not path.is_file():
            return []
        try:
            size = path.stat().st_size
            with path.open("rb") as f:
                if size > max_bytes:
                    f.seek(size - max_bytes)
                chunk = f.read()
            return chunk.decode("utf-8", errors="ignore").splitlines()
        except Exception:
            return []

    def _find_stage_for_level(self, level: int) -> Dict[str, Any]:
        stages = self._passive_data.get("stages") or []
        if not stages:
            return {}
        for st in stages:
            lo = int(st.get("level_min", 1))
            hi = int(st.get("level_max", 100))
            if lo <= level <= hi:
                return st
        return stages[-1] if level > int(stages[-1].get("level_max", 100)) else stages[0]

    # ---------- Tool Implementations ----------

    def tool_get_build_status(self) -> Dict[str, Any]:
        user_state = self._load_json(self.base_dir / "user_state.json", {})
        checked_nodes = user_state.get("checked_nodes") or {}
        checked_count = sum(1 for v in checked_nodes.values() if v)

        extra_paths: List[str] = []
        if user_state.get("log_path"):
            extra_paths.append(str(user_state["log_path"]))
        extra_paths.extend(self._acts_data.get("kakao_default_paths") or [])

        log_file = find_poe2_log_file(extra_paths)
        last_zone = ""
        last_level: Optional[int] = None
        matched_zone_info: Optional[Dict[str, Any]] = None

        if log_file is not None:
            parser = PoeLogParser(self._acts_data.get("log_patterns"))
            for line in self._read_tail_lines(log_file):
                ev = parser.parse_line(line)
                if ev is None:
                    continue
                if ev.kind == "zone":
                    last_zone = str(ev.value)
                elif ev.kind == "level":
                    last_level = int(ev.value)
            if last_zone:
                matched_zone_info = match_zone(last_zone, self._acts_data.get("zones") or [])

        stage = self._find_stage_for_level(last_level or 1)
        return {
            "build_name": self._passive_data.get("build_name", "POE2 1.0 레인저 데드아이 아이스샷"),
            "app_version": self.version_cfg.get("version", "1.0.0"),
            "log_file": str(log_file) if log_file else None,
            "last_zone": last_zone or None,
            "matched_zone": {
                "act": matched_zone_info.get("act"),
                "name_ko": matched_zone_info.get("name_ko"),
                "next_zone_ko": matched_zone_info.get("next_zone_ko"),
                "todo": matched_zone_info.get("todo", []),
                "tip": matched_zone_info.get("tip", ""),
            }
            if matched_zone_info
            else None,
            "last_level": last_level,
            "current_stage_id": stage.get("id"),
            "current_stage_title": stage.get("title"),
            "checked_passive_count": checked_count,
            "checked_nodes": [k for k, v in checked_nodes.items() if v],
            "guide_active": bool(user_state.get("guide_active", True)),
        }

    def tool_get_passive_plan(self, level: int) -> Dict[str, Any]:
        lvl = max(1, min(100, int(level)))
        stage = self._find_stage_for_level(lvl)
        if not stage:
            return {"error": "패시브 단계 데이터를 찾을 수 없습니다.", "level": lvl}
        return {
            "level": lvl,
            "stage_id": stage.get("id"),
            "title": stage.get("title"),
            "level_range": f"{stage.get('level_min')}~{stage.get('level_max')}",
            "summary": stage.get("summary", ""),
            "take_next": stage.get("take_next", []),
            "respec_remove": stage.get("respec_remove", []),
            "respec_add": stage.get("respec_add", []),
            "ascendancy_tip": stage.get("ascendancy_tip", ""),
            "anoint_tip": stage.get("anoint_tip", ""),
        }

    def tool_evaluate_item(self, item_text: str, level: int = 1) -> Dict[str, Any]:
        lvl = max(1, min(100, int(level)))
        user_state = self._load_json(self.base_dir / "user_state.json", {})
        stage = self._find_stage_for_level(lvl)
        ev = self._evaluator.evaluate(
            item_text,
            current_level=lvl,
            stage_id=str(stage.get("id") or ""),
            checked_nodes=user_state.get("checked_nodes") or {},
        )
        if not ev.is_poe_item:
            return {
                "is_poe_item": False,
                "message": "POE2 Ctrl+C 아이템 형식이 아닙니다 (아이템 종류/희귀도/구분선 '--------' 필요).",
            }

        quote = self.trade_client.lookup(
            item_name=ev.name,
            rarity=ev.rarity,
            item_class=ev.item_class,
            slot_key=ev.slot_key,
        )
        return {
            "is_poe_item": True,
            "name": ev.name,
            "rarity": ev.rarity,
            "item_class": ev.item_class,
            "slot_key": ev.slot_key,
            "slot_label_ko": ev.slot_label_ko,
            "item_level": ev.item_level,
            "req_level": ev.req_level,
            "req_level_warning": ev.req_level_warning,
            "context_summary": ev.context_summary,
            "score": ev.score,
            "grade": ev.grade,
            "verdict": ev.verdict,
            "stage_tip": ev.stage_tip,
            "matched_mods": [dataclasses.asdict(m) for m in ev.matched_mods],
            "price": dataclasses.asdict(quote),
        }

    def tool_lookup_trade_price(self, item_name: str, rarity: str = "Unique") -> Dict[str, Any]:
        quote = self.trade_client.lookup(item_name=item_name, rarity=rarity)
        return dataclasses.asdict(quote)

    def tool_send_tutorial_command(self, title: str, body: str) -> Dict[str, Any]:
        cmd_path = self.base_dir / "mcp_commands.json"
        existing = self._load_json(cmd_path, {"commands": []})
        commands = existing.get("commands") if isinstance(existing, dict) else []
        if not isinstance(commands, list):
            commands = []

        cmd = {
            "id": uuid.uuid4().hex[:12],
            "ts": round(time.time(), 3),
            "type": "tutorial_banner",
            "title": str(title).strip(),
            "body": str(body).strip(),
        }
        commands.append(cmd)
        commands = commands[-MAX_COMMAND_QUEUE:]

        tmp_path = cmd_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps({"commands": commands}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, cmd_path)

        return {
            "queued": True,
            "command": cmd,
            "queue_path": str(cmd_path),
            "queue_length": len(commands),
        }

    # ---------- JSON-RPC 2.0 Dispatcher ----------

    def handle_request(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = request.get("method")
        req_id = request.get("id")
        params = request.get("params") or {}

        # Notification (no id) -> no response
        if req_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": self.version_cfg.get("version", "1.0.0"),
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOL_DEFINITIONS},
            }

        if method == "tools/call":
            tool_name = params.get("name")
            args = params.get("arguments") or {}
            try:
                if tool_name == "get_build_status":
                    payload = self.tool_get_build_status()
                elif tool_name == "get_passive_plan":
                    payload = self.tool_get_passive_plan(level=int(args["level"]))
                elif tool_name == "evaluate_item":
                    payload = self.tool_evaluate_item(
                        item_text=str(args["item_text"]),
                        level=int(args.get("level", 1)),
                    )
                elif tool_name == "lookup_trade_price":
                    payload = self.tool_lookup_trade_price(
                        item_name=str(args["item_name"]),
                        rarity=str(args.get("rarity", "Unique")),
                    )
                elif tool_name == "send_tutorial_command":
                    payload = self.tool_send_tutorial_command(
                        title=str(args["title"]),
                        body=str(args["body"]),
                    )
                else:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
                    }

                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(payload, ensure_ascii=False, indent=2),
                            }
                        ],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"도구 실행 오류: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        """표준 입출력(newline-delimited 및 Content-Length 프레임 모두 지원) MCP 루프."""
        stdin_buf = sys.stdin.buffer
        stdout_buf = sys.stdout.buffer

        while True:
            raw_line = stdin_buf.readline()
            if not raw_line:
                break

            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue

            use_content_length = False
            if line.lower().startswith("content-length:"):
                use_content_length = True
                content_len = int(line.split(":", 1)[1].strip())
                # Consume remaining headers until blank line
                while True:
                    hdr = stdin_buf.readline()
                    if not hdr or hdr in (b"\r\n", b"\n"):
                        break
                body_bytes = stdin_buf.read(content_len)
                if not body_bytes:
                    break
                msg_text = body_bytes.decode("utf-8", errors="replace")
            else:
                msg_text = line

            try:
                req = json.loads(msg_text)
            except json.JSONDecodeError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                self._write_message(stdout_buf, err_resp, use_content_length)
                continue

            resp = self.handle_request(req)
            if resp is not None:
                self._write_message(stdout_buf, resp, use_content_length)

    @staticmethod
    def _write_message(stdout_buf: Any, payload: Dict[str, Any], use_content_length: bool) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if use_content_length:
            header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
            stdout_buf.write(header + encoded)
        else:
            stdout_buf.write(encoded + b"\n")
        stdout_buf.flush()


# ---------- MCP Client Auto-Registration ----------

def _get_mcp_entry() -> Dict[str, Any]:
    if getattr(sys, "frozen", False):
        return {
            "command": str(Path(sys.executable).resolve()),
            "args": ["--mcp-server"],
        }
    return {
        "command": str(Path(sys.executable).resolve()),
        "args": [str(Path(__file__).resolve())],
    }


def _default_mcp_config_paths(target: str) -> List[Tuple[str, Path]]:
    home = Path.home()
    appdata = Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming"))
    mapping = {
        "antigravity": home / ".gemini" / "antigravity" / "mcp_config.json",
        "claude": appdata / "Claude" / "claude_desktop_config.json",
    }
    if target == "all":
        return list(mapping.items())
    if target in mapping:
        return [(target, mapping[target])]
    raise ValueError(f"지원하지 않는 MCP 등록 대상입니다: {target} (antigravity | claude | all)")


def register_mcp_config(
    target: str,
    config_path_override: Optional[Path] = None,
) -> List[Dict[str, str]]:
    """지정 MCP 클라이언트 설정 JSON에 poe2-guide 항목을 백업 후 안전 병합 등록."""
    targets = (
        [(target, Path(config_path_override))]
        if config_path_override is not None
        else _default_mcp_config_paths(target)
    )
    entry = _get_mcp_entry()
    results: List[Dict[str, str]] = []

    for label, cfg_path in targets:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        data: Dict[str, Any] = {}
        backup_path_str = ""

        if cfg_path.exists():
            backup_path = cfg_path.with_suffix(cfg_path.suffix + f".bak.{int(time.time())}")
            shutil.copy2(cfg_path, backup_path)
            backup_path_str = str(backup_path)
            try:
                loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}

        servers = data.get("mcpServers")
        if not isinstance(servers, dict):
            servers = {}
        servers[SERVER_NAME] = entry
        data["mcpServers"] = servers

        tmp = cfg_path.with_suffix(cfg_path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, cfg_path)
        results.append(
            {
                "target": label,
                "config_path": str(cfg_path),
                "backup_path": backup_path_str,
                "status": "registered",
            }
        )

    return results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="POE2 오버레이 가이드 내장 MCP 서버")
    parser.add_argument(
        "--register-mcp",
        choices=["antigravity", "claude", "all"],
        help="MCP 클라이언트 설정 파일에 poe2-guide 서버를 안전하게 자동 등록",
    )
    args = parser.parse_args(argv)

    if args.register_mcp:
        res = register_mcp_config(args.register_mcp)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    server = Poe2GuideMCPServer()
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
