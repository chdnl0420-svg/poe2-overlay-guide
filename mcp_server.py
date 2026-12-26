"""POE2 오버레이 가이드 내장 표준 JSON-RPC 2.0 stdio MCP 서버.

- 외부 패키지 없이 순수 Python 표준 라이브러리만 사용 (PyInstaller 번들 100% 호환)
- 기존 가이드 도구와 로컬 제어·로그·업데이트 도구:
  1. get_build_status
  2. get_passive_plan
  3. evaluate_item
  4. lookup_trade_price
  5. send_tutorial_command
- CLI 옵션: --register-mcp <antigravity|claude|all>
"""

from __future__ import annotations

import argparse
import base64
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
from updater import (
    apply_payload_zip,
    check_for_update,
    get_app_base_dir,
    launch_installed_overlay,
    load_version_config,
    wait_for_pid_exit,
)
from play_runtime import state, guide_control, economy_confirm_control
from play_runtime.poe2_build_calculator import calculate_build_metrics_tool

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
    {
        "name": "calculate_build_metrics",
        "description": "POE2 정교한 DPS(합연산·곱연산·치명타·명중률·관통/저항)와 생존력(EHP: 체력·에쉴·PoE2 방어도 공식·원소/카오스 저항·회피/막기·초당 회복)을 계산하고, 후보 장비/패시브 비교(upgrade/sidegrade/downgrade) 및 화력 vs 생존 진단 반환",
        "inputSchema": {
            "type": "object",
            "properties": {
                "stats": {
                    "type": "object",
                    "description": "현재 캐릭터 공격/방어 스탯 딕셔너리",
                },
                "candidate_stats": {
                    "type": "object",
                    "description": "비교할 후보 장비/패시브 적용 후 스탯 딕셔너리 (선택)",
                },
                "current_item_text": {
                    "type": "string",
                    "description": "현재 착용 중인 아이템의 PoE2 Ctrl+C 한글/영문 텍스트 (선택)",
                },
                "candidate_item_text": {
                    "type": "string",
                    "description": "교체 후보 아이템의 PoE2 Ctrl+C 한글/영문 텍스트 (선택)",
                },
                "mods": {
                    "type": "string",
                    "description": "추가 적용할 패시브/아이템 모드 텍스트 (선택)",
                },
                "slot": {
                    "type": "string",
                    "description": "장비 부위(bow/quiver는 공격력 100% dps_only, 방어구는 생존력 중시). 미지정 시 아이템 텍스트에서 자동 판별",
                },
                "recent_death_rate": {
                    "type": "number",
                    "description": "최근 사망률 (0.0~1.0, 기본 0.0)",
                    "default": 0.0,
                },
                "clear_speed_norm": {
                    "type": "number",
                    "description": "최근 맵 클리어 속도 정규화 값 (0.0~1.0, 기본 0.5)",
                    "default": 0.5,
                },
                "failure_context": {
                    "type": "object",
                    "description": "높은 티어 맵 실패 시 3지선다 전략(raise_dps/raise_ehp/lower_tier) 판정용 문맥 (map_tier, deaths, clear_failed, currency_exalt_budget, unspent_passives)",
                },
            },
            "required": ["stats"],
            "additionalProperties": False,
        },
    },
]


PLAY_TOOLS = {
    "send_local_task": "실행 중인 앱에 가방 정리 요청을 전달합니다. 좌표나 키 입력은 받지 않습니다.",
    "game_panel": "Codex 직접 사용 금지. 사용자 게임 요청은 send_local_task를 이용합니다. hold로 입력을 멈추고 패널을 조작합니다. 좌표는 960px 게임 캡처 기준입니다.",
    "get_play_status": "가이드 버전과 로컬 연결, 플레이 모드, 입력 횟수, 하트비트, 자동 재개 상태를 확인합니다.",
    "get_play_log": "최근 이동·전투 또는 세션·부활 기록을 읽습니다. 파일 경로를 받지 않습니다.",
    "get_play_screenshot": "현재 실행 중인 자동 진행에서 최근 캡처한 게임 화면 한 장을 읽습니다.",
    "start_local_play": "열린 PoE2Guide에서 로컬 자동 진행을 시작합니다. 화면을 이 PC에서 분석합니다.",
    "stop_local_play": "열린 PoE2Guide에서 로컬 진행과 재실행 시 자동 재개를 중지합니다.",
    "check_update": "GitHub에서 가이드의 새 버전을 조회합니다. 다운로드하거나 설치하지 않습니다.",
    "update_guide": "열린 가이드에서 공식 업데이트 확인 및 설치를 요청합니다. 앱이 재시작되며 진행 중인 로컬 세션은 자동으로 재개됩니다.",
    "get_vision_practice_status": "실행 중인 PoE2Guide의 시각 AI 연습 플레이 상태, 후보 모델 해시, 준비 여부, 단계 및 카운터를 조회합니다.",
    "start_vision_practice": "명시적 확인(confirmed=true)과 get_vision_practice_status로 조회한 현재 후보 model_sha256을 검증해 실행 중인 PoE2Guide의 시각 AI 연습 플레이를 시작합니다.",
    "stop_vision_practice": "실행 중인 PoE2Guide의 시각 AI 연습 플레이만 명시적으로 중지합니다.",
    "get_learning_status": "실행 중인 PoE2Guide의 시각 AI 학습 상태, 단계, 진행률, 자동 학습 보류 여부, 오류 및 마지막 중지 결과를 조회합니다.",
    "stop_learning": "실행 중인 PoE2Guide의 수동 또는 자동 시각 AI 학습을 중지하고 종료를 확인합니다. for_update=true면 업데이트 실행 전까지 자동 학습을 일시 보류합니다.",
    "get_recording_status": "실행 중인 PoE2Guide의 데모 녹화 상태, 단계, 프레임·입력 수, 재개 예약 여부, 오류 및 마지막 중지 결과를 조회합니다.",
    "start_recording": "명시적 확인(confirmed=true)을 검증해 실행 중인 PoE2Guide의 데모 녹화를 시작합니다.",
    "stop_recording": "실행 중인 PoE2Guide의 데모 녹화를 중지·저장하고 종료 및 재개 예약 해제를 확인합니다. for_update=true면 업데이트 실행 전까지 자동 학습을 일시 보류합니다.",
    "get_pending_exalted_observations": "확정 대기 중인 최근 개인 화폐 탭 엑잘티드 잔액 전후 사실, 발생 시각, 행동 종류·맥락, 발급된 관측·행동 ID 및 필요한 추가 확인 항목만 읽기 전용으로 조회합니다.",
    "confirm_exalted_change": "사전 조회로 제시된 관측·행동 ID와 사용자의 명시적 동의·권한·출처·소유권·비출금·최종 확정 사실을 디스크와 대조 검증한 뒤에만 엑잘티드 변동을 기록하고 보상을 재평가합니다.",
}
for name, description in PLAY_TOOLS.items():
    properties = {}
    required = None
    if name=="send_local_task":
        properties={"message":{"type":"string","minLength":1,"maxLength":600}}
    if name == "game_panel":
        properties = {"action": {"type": "string", "enum": list(guide_control.PANEL_ACTIONS)},
                      "x": {"type": "integer"}, "y": {"type": "integer"}}
    if name == "get_play_log":
        properties = {"source": {"type": "string", "enum": ["agent", "session"], "default": "agent"},
                      "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20}}
    if name == "start_vision_practice":
        properties = {
            "confirmed": {"type": "boolean"},
            "model_sha256": {"type": "string", "minLength": 64, "maxLength": 64},
        }
        required = ["confirmed", "model_sha256"]
    if name == "start_recording":
        properties = {"confirmed": {"type": "boolean"}}
        required = ["confirmed"]
    if name in ("stop_learning", "stop_recording"):
        properties = {"for_update": {"type": "boolean"}}
    if name == "get_pending_exalted_observations":
        schema = economy_confirm_control.pending_observations_input_schema()
    elif name == "confirm_exalted_change":
        schema = economy_confirm_control.confirm_exalted_change_input_schema()
    else:
        schema = dict(type="object", properties=properties, additionalProperties=False)
        if required:
            schema["required"] = required
    TOOL_DEFINITIONS.append(dict(name=name, description=description, inputSchema=schema))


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

    def _play_status(self):
        root = state.ROOT
        bot = state.read(root / "reflex_bot_status.json")
        stream_file = root / "continuous_stream_status.json"
        stream = state.read(stream_file)
        local_train_status = Path(os.environ.get("LOCALAPPDATA") or "") / "Poe2Guide" / "training" / "vision_session_status.json"
        vision_status = state.read(local_train_status) if local_train_status.is_file() else state.read(root / "vision_session_status.json")
        rest_sched = vision_status.get("rest_schedule") if isinstance(vision_status, dict) else None
        if not isinstance(rest_sched, dict):
            rest_sched = {}
        live = stream.get("live") or {}
        overlay = state.read(root / "overlay_heartbeat.json")
        now = time.time()
        def fresh(ts):
            return isinstance(ts, (int, float)) and -.1 <= now-ts < 1.25
        running = bool(stream.get("running") and stream_file.exists() and fresh(stream_file.stat().st_mtime))
        ready = bool(running and bot.get("running") and fresh(bot.get("updatedAt"))
                     and overlay.get("running") and fresh(overlay.get("ts")))
        keys = ("mode", "currentZone", "moves", "attacks", "dodges", "deaths", "lastHpRatio",
                "lastMpRatio", "detectedMonsters", "stuckCount", "lastAction", "skills", "skillUses", "escapeSkills",
                "goalText", "questAudit", "combatAudit")
        result = {k: bot.get(k) for k in keys}
        resting_val = bool(rest_sched.get("resting")) if "resting" in rest_sched else bool(stream.get("resting", False))
        rest_rem_val = int(rest_sched.get("rest_remaining_sec", 0) or 0) if "rest_remaining_sec" in rest_sched else int(stream.get("restRemainingSec", 0) or 0)
        next_rest_val = int(rest_sched.get("next_rest_in_sec", 0) or 0) if "next_rest_in_sec" in rest_sched else int(stream.get("nextRestInSec", 0) or 0)
        result.update(version=load_version_config(self.base_dir)["version"], running=running,
                      modulesReady=ready, connected=running and live.get("state") == "local",
                      frames=live.get("frames", 0), resumeOnLaunch=(root / "resume_play.flag").is_file(),
                      resting=resting_val,
                      restRemainingSec=rest_rem_val,
                      nextRestInSec=next_rest_val,
                      restCycleCount=int(rest_sched.get("rest_cycle_count", 0) or 0),
                      learningDuringRest=bool(rest_sched.get("learning_during_rest", False)),
                      farmingFallback=bool(stream.get("farmingFallback", False)),
                      fallbackZone=str(stream.get("fallbackZone") or ""),
                      originZone=str(stream.get("originZone") or ""),
                      zoneDeaths=int(stream.get("zoneDeaths", 0) or 0),
                      instanceResets=int(stream.get("instanceResets", 0) or 0),
                      instanceResetNeeded=bool(stream.get("instanceResetNeeded", False)))
        return result

    def _play_tool(self, name, args):
        if name=="send_local_task":
            if not isinstance(args,dict) or set(args)!={"message"} or not isinstance(args["message"],str) or not 0<len(args["message"].strip())<=600:
                raise ValueError("게임 목표를 한 문장으로 전달하세요.")
            return guide_control.request(self.base_dir,name,args=args)
        if name == "game_panel":
            if not isinstance(args, dict) or set(args)-{"action","x","y"} or args.get("action") not in guide_control.PANEL_ACTIONS:
                raise ValueError("지원하지 않는 패널 작업입니다.")
            return guide_control.request(self.base_dir, name, args=args)
        if name == "start_vision_practice":
            if not isinstance(args, dict) or set(args) != {"confirmed", "model_sha256"}:
                raise ValueError("confirmed=true와 현재 후보 model_sha256이 필요합니다.")
            if args.get("confirmed") is not True:
                raise ValueError("연습 플레이 시작에는 confirmed=true가 필요합니다.")
            sha = args.get("model_sha256")
            if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise ValueError("유효한 64자리 소문자 model_sha256이 필요합니다.")
            payload = {
                "confirmed": True,
                "model_sha256": sha,
                "request_id": uuid.uuid4().hex,
                "issued_at": time.time(),
            }
            return guide_control.request(self.base_dir, name, args=payload)
        if name == "start_recording":
            if not isinstance(args, dict) or set(args) != {"confirmed"}:
                raise ValueError("녹화 시작에는 confirmed=true만 전달해야 합니다.")
            if args.get("confirmed") is not True:
                raise ValueError("녹화 시작에는 confirmed=true가 필요합니다.")
            payload = {
                "confirmed": True,
                "request_id": uuid.uuid4().hex,
                "issued_at": time.time(),
            }
            return guide_control.request(self.base_dir, name, args=payload)
        if name in ("stop_learning", "stop_recording"):
            if not isinstance(args, dict) or set(args) - {"for_update"}:
                raise ValueError("지원하지 않는 인자입니다.")
            if "for_update" in args and type(args["for_update"]) is not bool:
                raise ValueError("for_update는 불리언 값이어야 합니다.")
            payload = {"for_update": bool(args.get("for_update", False))}
            return guide_control.request(self.base_dir, name, args=payload)
        if name == "get_pending_exalted_observations":
            payload = economy_confirm_control.validate_pending_query_args(args)
            return guide_control.request(self.base_dir, name, args=payload)
        if name == "confirm_exalted_change":
            payload = economy_confirm_control.validate_confirm_args(args)
            return guide_control.request(self.base_dir, name, args=payload)
        if not isinstance(args, dict) or set(args) - ({"source", "limit"} if name == "get_play_log" else set()):
            raise ValueError("지원하지 않는 인자입니다.")
        if name == "get_play_status":
            return self._play_status()
        if name == "get_play_log":
            source, limit = args.get("source", "agent"), args.get("limit", 20)
            if source not in ("session", "agent") or type(limit) is not int or not 1 <= limit <= 100:
                raise ValueError("source는 session 또는 agent, limit은 1~100 사이 정수입니다.")
            events = []
            for line in self._read_tail_lines(state.ROOT / (source + ".jsonl"), 256*1024):
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict) and "event" in event:
                    events.append(event)
            return events[-limit:]
        if name == "get_play_screenshot":
            if not self._play_status()["modulesReady"]:
                raise RuntimeError("게임 화면이 갱신되고 있지 않습니다.")
            folder = state.ROOT / "reflex_live_frames"
            frames = [folder / f"frame_{i}.jpg" for i in range(12)]
            for path in sorted((p for p in frames if p.is_file() and not p.is_symlink()),
                               key=lambda p: p.stat().st_mtime, reverse=True):
                info = path.stat()
                if not 0 <= time.time()-info.st_mtime < 2 or info.st_size > 2_000_000:
                    continue
                data = path.read_bytes()
                if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
                    return {"type": "image", "mimeType": "image/jpeg", "data": base64.b64encode(data).decode("ascii")}
            raise RuntimeError("최근 게임 캡처가 없습니다.")
        if name == "check_update":
            cfg = load_version_config(self.base_dir)
            info = check_for_update(cfg["version"], cfg["github_repo"], installer_asset_name=cfg["installer_asset_name"])
            if not info.download_url:
                raise RuntimeError("공식 릴리스 조회에 실패했습니다.")
            return dict(current=info.current_version, latest=info.latest_version, available=info.has_update)
        return guide_control.request(self.base_dir, name)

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

    def tool_calculate_build_metrics(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(arguments, dict) or not isinstance(arguments.get("stats"), dict):
            raise ValueError("stats 딕셔너리가 필요합니다.")
        return calculate_build_metrics_tool(arguments)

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
                if tool_name in PLAY_TOOLS:
                    payload = self._play_tool(tool_name, args)
                    if tool_name == "get_play_screenshot":
                        return dict(jsonrpc="2.0", id=req_id, result=dict(content=[payload], isError=False))
                elif tool_name == "get_build_status":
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
                elif tool_name == "calculate_build_metrics":
                    payload = self.tool_calculate_build_metrics(args)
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

def codex_registered() -> bool:
    import tomllib
    config = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml"
    try:
        servers = tomllib.loads(config.read_text(encoding="utf-8-sig")).get("mcp_servers", {})
        entry = servers.get(SERVER_NAME, {})
        return bool(entry.get("enabled", True) and entry.get("command"))
    except (OSError, ValueError, AttributeError):
        return False


def _get_mcp_entry() -> Dict[str, Any]:
    if getattr(sys, "frozen", False):
        return {
            "command": str(Path(sys.executable).resolve().with_name("Poe2GuideMCP.exe")),
            "args": [],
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
    parser.add_argument(
        "--apply-update",
        action="store_true",
        help="payload.zip을 검증·적용하고 오버레이를 재실행",
    )
    parser.add_argument("--payload", type=str, default="", help="적용할 payload.zip 경로")
    parser.add_argument("--install-dir", type=str, default="", help="설치 대상 폴더")
    parser.add_argument("--wait-pid", type=int, default=0, help="종료를 기다릴 기존 프로세스 PID")
    parser.add_argument("--sha256", type=str, default="", help="payload.zip 예상 SHA256")
    parser.add_argument("--no-launch", action="store_true", help="적용 후 오버레이 자동 실행 생략")
    args = parser.parse_args(argv)

    if args.apply_update:
        if not args.payload:
            raise ValueError("--apply-update에는 --payload가 필요합니다.")
        payload_path = Path(args.payload)
        dest_dir = Path(args.install_dir) if args.install_dir else get_app_base_dir()
        if args.wait_pid > 0:
            wait_for_pid_exit(args.wait_pid, timeout=15.0)
        res = apply_payload_zip(
            payload_path,
            dest_dir,
            expected_sha256=args.sha256,
            clean_previous=True,
        )
        try:
            payload_path.unlink(missing_ok=True)
        except OSError:
            pass
        if not args.no_launch:
            launch_installed_overlay(Path(res["install_dir"]))
        return 0

    if args.register_mcp:
        res = register_mcp_config(args.register_mcp)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    server = Poe2GuideMCPServer()
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
