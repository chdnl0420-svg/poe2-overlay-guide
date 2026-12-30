"""카카오게임즈 POE2 (KakaoClient.txt / Client.txt) 실시간 로그 파서 및 감시기."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class LogEvent:
    kind: str  # "zone" | "level" | "quest" | "instance"
    value: Any
    raw_line: str = ""


class PoeLogParser:
    """한글(카카오게임즈) 및 영문 POE2 로그에서 지역 진입과 레벨업을 파싱합니다."""

    # 기본 폴백 패턴 (JSON에 커스텀 패턴이 있으면 함께 사용)
    # 실제 카카오 POE2 KakaoClient.txt 실측 포맷:
    #   [INFO Client ...] [SCENE] Set Source [진흙 토굴]
    #   [INFO Client ...] [LOADING SCREEN] (진흙 토굴) Duration = 2.73485 seconds
    BUILTIN_ZONE_PATTERNS = [
        re.compile(r"\[SCENE\]\s+Set Source\s+\[([^\]]+)\]\s*$"),
        re.compile(r"\[LOADING SCREEN\]\s+\(([^)]+)\)\s+Duration\s*="),
        re.compile(r":\s*(.+?)(?:에|으로)\s*(?:진입했습니다|입장했습니다)\.?\s*$"),
        re.compile(r":\s*You have entered\s+(.+?)\.?\s*$", re.IGNORECASE),
    ]
    IGNORED_ZONE_NAMES = {
        "(null)",
        "null",
        "none",
        "login",
        "characterselect",
        "select",
        "title",
        "credits",
    }
    BUILTIN_LEVEL_PATTERNS = [
        re.compile(r":\s*.+?님(?:이|께서)?\s*(\d+)\s*레벨(?:이 되었습니다|을 달성했습니다)\.?\s*$"),
        re.compile(r":\s*.+?(?:이\(가\)|가|이)\s*(\d+)\s*레벨(?:이 되었습니다|을 달성했습니다)\.?\s*$"),
        re.compile(r":\s*.+?\s+is now level\s+(\d+)\.?\s*$", re.IGNORECASE),
    ]
    # 실제 POE2 인스턴스 생성 로그: Generating level 4 area "G1_4" with seed 2927898530
    INSTANCE_SEED_PATTERN = re.compile(
        r'Generating\s+level\s+\d+\s+area\s+"([^"]+)"\s+with\s+seed\s+(\d+)',
        re.IGNORECASE,
    )
    # 퀘스트 완료 · 보스 처치 · 영구 스탯/스킬 포인트 보상 · 거점 활성화 시스템 로그 패턴
    # (반드시 시스템 메시지 ']' 뒤 ': ' 접두사만 매칭해 유저 채팅 #, $, @, %, & 오탐을 100% 차단)
    _SYS_MSG_PREFIX_RE = re.compile(r"\]\s*:\s*(.+)$")
    BUILTIN_QUEST_PATTERNS = [
        re.compile(r"(?:퀘스트.*(?:완료|달성)|보상을\s*획득했습니다)"),
        re.compile(r"처치했습니다"),
        re.compile(
            r"(?:패시브\s*스킬\s*포인트|스킬\s*포인트|영구|냉기\s*저항|화염\s*저항|번개\s*저항|최대\s*생명력|정신력)"
            r".*?(?:획득|증가|보상|받았습니다)"
        ),
        re.compile(r"(?:거점|웨이포인트).*?(?:활성화|개방|발견)"),
        re.compile(r"(?:You have completed|Quest completed|has been slain|You have slain)", re.IGNORECASE),
        re.compile(r"(?:received.*(?:passive skill point|book of specialisation|permanent)|waypoint.*activated)", re.IGNORECASE),
    ]

    def __init__(self, log_patterns: Optional[Dict[str, str]] = None) -> None:
        self.zone_patterns: List[re.Pattern[str]] = []
        self.level_patterns: List[re.Pattern[str]] = []
        if log_patterns:
            for key in ("zone_ko", "zone_en"):
                pat = log_patterns.get(key)
                if pat:
                    try:
                        self.zone_patterns.append(re.compile(pat, re.IGNORECASE))
                    except re.error:
                        pass
            for key in ("level_ko", "level_en"):
                pat = log_patterns.get(key)
                if pat:
                    try:
                        self.level_patterns.append(re.compile(pat, re.IGNORECASE))
                    except re.error:
                        pass
        self.zone_patterns.extend(self.BUILTIN_ZONE_PATTERNS)
        self.level_patterns.extend(self.BUILTIN_LEVEL_PATTERNS)

    def parse_line(self, line: str) -> Optional[LogEvent]:
        text = line.strip()
        if not text:
            return None
        inst_m = self.INSTANCE_SEED_PATTERN.search(text)
        if inst_m:
            area_code = inst_m.group(1).strip()
            seed = inst_m.group(2).strip()
            if area_code and seed:
                return LogEvent(
                    kind="instance",
                    value={
                        "area_code": area_code,
                        "seed": seed,
                        "instance_key": f"{area_code}__{seed}",
                    },
                    raw_line=text,
                )
        for pat in self.zone_patterns:
            m = pat.search(text)
            if m:
                zone_name = m.group(1).strip().strip("'\"[]")
                if zone_name and zone_name.lower() not in self.IGNORED_ZONE_NAMES:
                    return LogEvent(kind="zone", value=zone_name, raw_line=text)
        for pat in self.level_patterns:
            m = pat.search(text)
            if m:
                try:
                    lvl = int(m.group(1))
                    if 1 <= lvl <= 100:
                        return LogEvent(kind="level", value=lvl, raw_line=text)
                except ValueError:
                    pass
        sys_m = self._SYS_MSG_PREFIX_RE.search(text)
        if sys_m:
            msg = sys_m.group(1).strip()
            if msg and msg[0] not in ("#", "$", "@", "%", "&"):
                for qpat in self.BUILTIN_QUEST_PATTERNS:
                    if qpat.search(msg):
                        return LogEvent(kind="quest", value=msg, raw_line=text)
        return None


def normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def match_zone(zone_name: str, zones: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """감지된 지역명(한글/영문)을 acts_zones.json 목록에서 매칭합니다."""
    if not zone_name:
        return None
    target = normalize_name(zone_name)
    # 1) 완전 일치 우선
    for z in zones:
        if normalize_name(z.get("name_ko", "")) == target or normalize_name(z.get("name_en", "")) == target:
            return z
    # 2) 부분 포함 매칭 (예: '클리어펠 야영지 (잔혹)' 등)
    for z in zones:
        ko = normalize_name(z.get("name_ko", ""))
        en = normalize_name(z.get("name_en", ""))
        if (ko and (ko in target or target in ko)) or (en and (en in target or target in en)):
            return z
    return None


def find_poe2_log_file(extra_paths: Optional[List[str]] = None) -> Optional[Path]:
    """카카오게임즈 POE2(KakaoClient.txt) 및 글로벌(Client.txt) 로그를 자동 탐색합니다."""
    candidates: List[Path] = []
    if extra_paths:
        candidates.extend(Path(p) for p in extra_paths)

    # C:, D:, E: 드라이브 주요 설치 경로 추가 탐색
    common_relatives = [
        r"Kakaogames\Path of Exile2\logs\KakaoClient.txt",
        r"Daum Games\Path of Exile 2\logs\KakaoClient.txt",
        r"Daum Games\Path of Exile2\logs\KakaoClient.txt",
        r"DaumGames\Path of Exile 2\logs\KakaoClient.txt",
        r"DaumGames\Path of Exile2\logs\KakaoClient.txt",
        r"KakaoGames\Path of Exile 2\logs\KakaoClient.txt",
        r"Games\Path of Exile 2\logs\KakaoClient.txt",
        r"Games\Path of Exile2\logs\KakaoClient.txt",
        r"Program Files (x86)\Grinding Gear Games\Path of Exile 2\logs\Client.txt",
        r"Program Files\Grinding Gear Games\Path of Exile 2\logs\Client.txt",
        r"Program Files (x86)\Steam\steamapps\common\Path of Exile 2\logs\Client.txt",
        r"SteamLibrary\steamapps\common\Path of Exile 2\logs\Client.txt",
    ]
    for drive in ("C:", "D:", "E:", "F:"):
        for rel in common_relatives:
            candidates.append(Path(f"{drive}\\{rel}"))

    # 존재하는 파일 중 가장 최근 수정된 로그 선택
    existing: List[Tuple[float, Path]] = []
    seen = set()
    for p in candidates:
        key = str(p).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            if p.is_file():
                existing.append((p.stat().st_mtime, p))
        except OSError:
            continue
    if not existing:
        return None
    existing.sort(key=lambda item: item[0], reverse=True)
    return existing[0][1]


class LogTailWatcher:
    """POE2 클라이언트 로그 파일 끝(tail)을 논블로킹으로 감시합니다."""

    def __init__(
        self,
        parser: PoeLogParser,
        log_path: Optional[Path] = None,
        on_raw_line: Optional[Callable[[str], None]] = None,
        on_quest_progress: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.parser = parser
        self.log_path: Optional[Path] = log_path
        self.on_live_line: Optional[Callable[[str], None]] = None
        self.on_raw_line: Optional[Callable[[str], None]] = on_raw_line
        self.on_quest_progress: Optional[Callable[[str], None]] = on_quest_progress
        self._offset: int = 0
        self._initialized: bool = False
        self.last_area_code: str = ""
        self.last_area_seed: str = ""
        self.last_instance_key: str = ""

    @property
    def current_instance_key(self) -> str:
        return self.last_instance_key

    def _record_event_state(self, ev: LogEvent) -> None:
        if ev.kind == "instance" and isinstance(ev.value, dict):
            self.last_area_code = str(ev.value.get("area_code") or "")
            self.last_area_seed = str(ev.value.get("seed") or "")
            self.last_instance_key = str(ev.value.get("instance_key") or "")

    def set_path(self, path: Optional[Path]) -> List[LogEvent]:
        self.log_path = path
        self._offset = 0
        self._initialized = False
        self.last_area_code = ""
        self.last_area_seed = ""
        self.last_instance_key = ""
        return self.read_initial_tail()

    def read_initial_tail(self, max_bytes: int = 524288) -> List[LogEvent]:
        """연결 직후 파일 끝부분에서 마지막 지역/레벨 정보를 추출합니다."""
        if not self.log_path or not self.log_path.is_file():
            return []
        try:
            size = self.log_path.stat().st_size
            start = max(0, size - max_bytes)
            with self.log_path.open("rb") as f:
                f.seek(start)
                chunk = f.read()
                self._offset = f.tell()
            self._initialized = True
            text = chunk.decode("utf-8", errors="replace")
            events: List[LogEvent] = []
            for line in text.splitlines():
                if self.on_raw_line is not None:
                    try:
                        self.on_raw_line(line)
                    except Exception:
                        pass
                ev = self.parser.parse_line(line)
                if ev:
                    self._record_event_state(ev)
                    events.append(ev)
                    if ev.kind == "quest" and self.on_quest_progress is not None:
                        try:
                            self.on_quest_progress(str(ev.value))
                        except Exception:
                            pass
            return events
        except OSError:
            return []

    def poll(self) -> List[LogEvent]:
        """새로 추가된 로그 라인만 읽어 이벤트를 반환합니다."""
        if not self.log_path or not self.log_path.is_file():
            return []
        if not self._initialized:
            return self.read_initial_tail()
        try:
            size = self.log_path.stat().st_size
            if size < self._offset:
                # 로그 파일이 새로 생성되거나 잘린 경우
                self._offset = 0
            if size == self._offset:
                return []
            with self.log_path.open("rb") as f:
                f.seek(self._offset)
                chunk = f.read()
                self._offset = f.tell()
            text = chunk.decode("utf-8", errors="replace")
            events: List[LogEvent] = []
            for line in text.splitlines():
                if self.on_live_line is not None:
                    try:
                        self.on_live_line(line)
                    except Exception:
                        pass
                if self.on_raw_line is not None:
                    try:
                        self.on_raw_line(line)
                    except Exception:
                        pass
                ev = self.parser.parse_line(line)
                if ev:
                    self._record_event_state(ev)
                    events.append(ev)
                    if ev.kind == "quest" and self.on_quest_progress is not None:
                        try:
                            self.on_quest_progress(str(ev.value))
                        except Exception:
                            pass
            return events
        except OSError:
            return []
