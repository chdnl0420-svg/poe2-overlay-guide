"""POE2 화면 텍스트(WinRT OCR) · 클라이언트 로그 기반 현재 맵/퀘스트 목적지 매칭 및 맵 전환 초기화 모듈.

- `KakaoClient.txt` / `Client.txt` 구역 진입 로그 + 우측 상단 퀘스트/구역 OCR(1.8초 비동기 캐시)로 현재 맵과 목표를 추적합니다.
- 맵이 바뀌는 순간(`prev_zone != current_zone`) 즉시 `zone_changed=True` 신호를 발생시켜 방문 기록/차단 방향/트랙/목적지를 일괄 전환합니다.
- 화면 내 어두운 라벨(`거점`, `검문소`, `통곡의 길`, `데샤르의 첨탑` 등)을 읽어 목적지 일치 시 `GOAL`로, 불일치/거점이면 차단 대상으로 분류합니다.
"""
from __future__ import annotations

import base64
from functools import lru_cache
import json
import math
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

POE2_LOG_CANDIDATES: Tuple[str, ...] = (
    r"C:\Kakaogames\Path of Exile2\logs\KakaoClient.txt",
    r"C:\DaumGames\Path of Exile 2\logs\KakaoClient.txt",
    r"C:\Program Files (x86)\Grinding Gear Games\Path of Exile 2\logs\Client.txt",
    r"C:\Program Files (x86)\Steam\steamapps\common\Path of Exile 2\logs\Client.txt",
)

ALWAYS_AVOID_KEYWORDS: Tuple[str, ...] = (
    "거점",
    "거주",
    "거쥐",
    "거징",
    "거짐",
    "waypoint",
    "검문소",
    "체크포인트",
    "체크포인",
    "checkpoint",
)

_ZONE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\[LOADING SCREEN\]\s*\((.+?)\)\s*Duration\s*=", re.IGNORECASE),
    re.compile(r"\]\s*:\s*(.+?)(?:에 진입했습니다|에 들어왔습니다)\.?\s*$"),
    re.compile(r"\]\s*(?::\s*)?You have entered\s+(.+?)\.?\s*$", re.IGNORECASE),
    re.compile(r"\[SCENE\]\s*Set Source\s*\[(.+?)\]", re.IGNORECASE),
)

_NON_ZONE_SCENE_RE = re.compile(r"^(?:\(null\)|\d+장|act\s*\d+|world|login|character|title)$", re.IGNORECASE)

_MOVE_OBJECTIVE_RE = re.compile(
    r"([가-힣A-Za-z0-9\s]{2,20}?)(?:으로|로|에)\s*(?:이동|진입|가기|들어가기|이동하기)"
)


def normalize_ko_text(text: str) -> str:
    """공백·문장부호를 제거해 OCR 미세 오차에 강인한 소문자 비교 문자열을 만듭니다."""
    cleaned = re.sub(r"[^가-힣A-Za-z0-9]", "", str(text or ""))
    return cleaned.lower()


def find_poe2_log_path() -> Optional[Path]:
    """실존하는 POE2 클라이언트 로그 파일 경로를 탐색합니다."""
    try:
        appdata = os.environ.get("APPDATA", "")
        if appdata:
            st_file = Path(appdata) / "Poe2Guide" / "user_state.json"
            if st_file.exists():
                data = json.loads(st_file.read_text(encoding="utf-8"))
                lp = str(data.get("log_path") or "").strip()
                if lp and Path(lp).exists():
                    return Path(lp)
    except Exception:
        pass
    for cand in POE2_LOG_CANDIDATES:
        p = Path(cand)
        if p.exists():
            return p
    return None


def parse_zone_entry_line(line: str) -> Optional[str]:
    """클라이언트 로그 한 줄에서 플레이어가 진입한 구역 이름을 추출합니다 (파티원 입장·Act 화면 제외)."""
    s = str(line or "").strip()
    if not s:
        return None
    if "님이 " in s or "has joined the area" in s.lower():
        return None
    for pat in _ZONE_PATTERNS:
        m = pat.search(s)
        if m:
            zone = m.group(1).strip().rstrip(".")
            if zone and not _NON_ZONE_SCENE_RE.match(zone):
                return zone
    return None


def read_latest_zone_from_log(log_path: Optional[Path], tail_bytes: int = 65536, *, since_byte: int = 0) -> Optional[str]:
    """로그 파일 끝부분(tail_bytes)을 역순 탐색해 가장 최근 진입한 구역 이름을 반환합니다."""
    if log_path is None:
        return None
    try:
        p = Path(log_path)
        if not p.exists():
            return None
        with p.open("rb") as fp:
            pos = fp.seek(0, os.SEEK_END)
            carry = b""
            while pos:
                size = min(pos, max(1, tail_bytes))
                pos -= size
                fp.seek(pos)
                lines = (fp.read(size) + carry).split(b"\n")
                carry = lines.pop(0) if pos else b""
                for line in reversed(lines):
                    if b"]" in line:
                        zone = parse_zone_entry_line(line.decode("utf-8", errors="replace"))
                        if zone:
                            return zone
                if pos + len(carry) <= since_byte:
                    break
    except Exception:
        return None
    return None


def build_goal_profile(
    current_zone: str,
    quest_objective: str = "",
    visited_zones: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """현재 맵 이름과 퀘스트 목표에 따라 목적지 키워드·회피 키워드를 자동 구성합니다."""
    zone = str(current_zone or "").strip()
    obj = str(quest_objective or "").strip()
    zone_norm = normalize_ko_text(zone)
    obj_norm = normalize_ko_text(obj)

    goal_keywords: List[str] = []
    avoid_keywords: List[str] = list(ALWAYS_AVOID_KEYWORDS)
    goal_summary = ""

    if zone_norm=="모래에휩쓸린습지":
        goal_keywords=["지구라트 야영지","지구라트"]
        goal_summary="지구라트 찾기"
    elif "정글유적" in zone_norm:
        goal_keywords=["독액 지하실","침수된 도시","성가신 들개"]
        goal_summary="독액 지하실 · 침수된 도시"
    elif "독액지하실" in zone_norm:
        goal_keywords=["독액","정글 유적"]
        goal_summary="독액 지하실 보상"
    elif "아자크습지대" in zone_norm:
        goal_keywords=["이그나그둑","습지 마녀","침수된 도시"]
        goal_summary="이그나그둑 (영구 정신력)"
    elif "침수된도시" in zone_norm:
        goal_keywords=["아자크 습지대","혼돈의 사원","더러운 첨탑"]
        goal_summary="아자크 습지대 · 혼돈의 사원"
    elif "통곡의길" in zone_norm:
        goal_keywords = ["데샤르의 첨탑"]
        avoid_keywords.append("데샤르")
        goal_summary = "데샤르의 첨탑"
    elif "데샤르의첨탑" in zone_norm:
        goal_keywords = ["자만라", "흉물 자만라"]
        avoid_keywords.extend(["통곡의 길", "데샤르"])
        goal_summary = "흉물 자만라"
    elif "데샤르" in zone_norm:
        goal_keywords = ["데샤르의 첨탑", "가루칸"]
        avoid_keywords.extend(["통곡의 길"])
        goal_summary = "데샤르의 첨탑"

    if obj:
        m = _MOVE_OBJECTIVE_RE.search(obj)
        if m:
            target_place = m.group(1).strip()
            t_norm = normalize_ko_text(target_place)
            if t_norm and t_norm not in zone_norm:
                if target_place not in goal_keywords:
                    goal_keywords.insert(0, target_place)
                if not goal_summary:
                    goal_summary = target_place
        tokens = [
            tok for tok in re.split(r"[\s·•:]+", obj)
            if len(normalize_ko_text(tok)) >= 2
            and normalize_ko_text(tok) not in ("이동하기", "쓰러뜨리기", "처치하기", "찾기", "열기", "대화하기", "가기")
        ]
        for tok in tokens[:4] if not goal_keywords else ():
            if normalize_ko_text(tok) not in zone_norm and tok not in goal_keywords:
                goal_keywords.append(tok)
        if not goal_summary and tokens:
            goal_summary = " ".join(tokens[:2])

    if visited_zones:
        for vz in visited_zones:
            vzs = str(vz or "").strip()
            vn = normalize_ko_text(vzs)
            if vn and vn != zone_norm and vzs not in avoid_keywords:
                if not any(normalize_ko_text(g) == vn for g in goal_keywords):
                    avoid_keywords.append(vzs)

    if not goal_summary:
        goal_summary = goal_keywords[0] if goal_keywords else (zone or "미탐험 탐색")

    return {
        "currentZone": zone,
        "questObjective": obj,
        "goalKeywords": goal_keywords,
        "avoidKeywords": avoid_keywords,
        "goalSummary": goal_summary,
    }


def _fuzzy_match_keyword(text_norm: str, kw_norm: str) -> bool:
    if not text_norm or not kw_norm:
        return False
    if kw_norm in text_norm or (len(text_norm) >= 2 and text_norm in kw_norm):
        return True
    if len(kw_norm) >= 3 and len(text_norm) >= 3:
        bigrams_kw = {kw_norm[i:i + 2] for i in range(len(kw_norm) - 1)}
        bigrams_tx = {text_norm[i:i + 2] for i in range(len(text_norm) - 1)}
        overlap = len(bigrams_kw & bigrams_tx)
        if overlap >= max(2, len(bigrams_kw) // 2):
            return True
    return False


def is_waypoint_label(text: str) -> bool:
    normalized = normalize_ko_text(text)
    return any(_fuzzy_match_keyword(normalized, word) for word in ALWAYS_AVOID_KEYWORDS)


def is_interaction_label(text: str) -> bool:
    tn = normalize_ko_text(text)
    return is_waypoint_label(text) or any(word in tn for word in (
        "상자", "성소", "제단", "보급품", "보관함", "금고", "길드보관함", "우물", "탐험일지", "자르카", "두건쓴자", "chest", "shrine", "stash",
    ))


def classify_label_target(text: str, goal_profile: Dict[str, Any]) -> str:
    """화면 라벨 텍스트를 'avoid'(거점/검문소/타맵), 'goal'(목적지 일치), 'neutral' 중 하나로 분류합니다."""
    tn = normalize_ko_text(text)
    if not tn or len(tn) < 2:
        return "neutral"

    if is_interaction_label(tn):
        return "avoid"

    current_zone_norm = normalize_ko_text(str(goal_profile.get("currentZone") or ""))

    if tn == current_zone_norm:
        return "neutral"
    if tn == "데샤르의첨탑" and current_zone_norm in ("통곡의길", "데샤르"):
        return "goal"

    for akw in goal_profile.get("avoidKeywords") or []:
        an = normalize_ko_text(akw)
        if not an:
            continue
        if an in current_zone_norm and an != current_zone_norm:
            if tn == an or (an in tn and current_zone_norm not in tn):
                return "avoid"
            continue
        if _fuzzy_match_keyword(tn, an):
            return "avoid"

    if any(verb in tn for verb in ("찾기", "이동하기", "처치하기", "쓰러뜨리기", "대화하기", "열기")):
        return "neutral"

    for gkw in goal_profile.get("goalKeywords") or []:
        gn = normalize_ko_text(gkw)
        if not gn:
            continue
        if tn == gn:
            return "goal"
        if len(gn) >= 4 and len(tn) >= 4 and abs(len(tn) - len(gn)) <= 2 and _fuzzy_match_keyword(tn, gn):
            return "goal"
    return "neutral"


@lru_cache(maxsize=1)
def _label_features() -> Dict[str, np.ndarray]:
    with np.load(Path(__file__).with_name("poe2_label_features.npz"), allow_pickle=False) as features:
        return dict(features)


def stash_pair(gray):
    if gray.shape != (576,960):
        return None
    features = _label_features()
    scores=cv2.matchTemplate(gray[30:416,75:878],features["guild"],cv2.TM_CCOEFF_NORMED)
    for _ in range(2):
        _,score,_,(x,y)=cv2.minMaxLoc(scores)
        if score<.70:
            return None
        gx,gy=x+75+24,y+30+6
        below=gray[gy+14:gy+55,gx-53:gx+54]
        _,score,_,(u,v)=cv2.minMaxLoc(cv2.matchTemplate(below,features["stash"],cv2.TM_CCOEFF_NORMED))
        if score>=.69 and abs(u+15-53)<=25:
            return (gx,gy),(gx-53+u+15,gy+14+v+6)
        scores[max(0,y-8):y+9,max(0,x-24):x+25]=0
    return None


def _match_local_labels(img: np.ndarray) -> Tuple[str, List[Dict[str, Any]]]:
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    field = gray[int(h*0.10):int(h*0.965), int(w*0.11):int(w*0.90)]
    title = gray[int(h*0.06):int(h*0.105), int(w*0.90):]
    zone = ""
    labels = []
    names = {"tower": "데샤르의 첨탑", "road": "통곡의 길", "checkpoint": "체크포인트", "waypoint": "거점"}
    pair = stash_pair(gray)
    if pair:
        for (cx,cy), name, width in zip(pair, ("길드 보관함","보관함"), (48,30)):
            labels.append(dict(x=cx-width//2, y=cy-6, w=width, h=12, text=name, score=1.0))
    for key, feature in _label_features().items():
        if key in ("guild","stash","allocate","hood","zarka","zarkamap","primarytab","sparetab","currencytab","skilltab","maptab","deliriumtab","essencetab","materialtab","tablettab","flasktab","towngate","marshreturn","dialogexit"):
            continue
        name, _, kind = key.partition("_")
        zone_header = kind == "zone"
        roi = title if zone_header else field
        scale = h / 576.0
        if scale != 1:
            feature = cv2.resize(feature, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if min(feature.shape) < 4 or any(a < b for a, b in zip(roi.shape, feature.shape)):
            continue
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(roi, feature, cv2.TM_CCOEFF_NORMED))
        if score < (0.66 if zone_header else 0.61 if name == "waypoint" else 0.64):
            continue
        if zone_header:
            zone = names[name]
        else:
            labels.append({"x": x + int(w*0.11), "y": y + int(h*0.10), "w": feature.shape[1],
                           "h": feature.shape[0], "text": names[name], "score": score})
    labels.sort(key=lambda item: -item["score"])
    return zone, labels


def match_portal_label(gray: np.ndarray, x: int, y: int) -> str:
    h, w = gray.shape[:2]
    scale = h / 576.0
    area = gray[max(0, y-round(20*scale)):y, max(0, x-round(31*scale)):x+round(31*scale)]
    best, label = 0.60, ""
    for name, text in (("tower_icon", "데샤르의 첨탑"), ("road_icon", "통곡의 길")):
        feature = _label_features()[name]
        if scale != 1:
            feature = cv2.resize(feature, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if any(a < b for a, b in zip(area.shape, feature.shape)):
            continue
        _, score, _, _ = cv2.minMaxLoc(cv2.matchTemplate(area, feature, cv2.TM_CCOEFF_NORMED))
        if score > best:
            best, label = score, text
    return label


def extract_dark_label_boxes_bgr(img_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """화면 중앙 플레이 영역에서 어두운 명판(거점/체크포인트/출입구/보급품 이름표) 바운딩 박스를 추출합니다."""
    if img_bgr is None or img_bgr.ndim != 3:
        return []
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 160:
        return []

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dark = (gray <= 45).astype(np.uint8) * 255
    dark[:int(h * 0.015), :] = 0
    dark[int(h * 0.80):, :] = 0
    dark[:, :int(w * 0.015)] = 0
    dark[:, int(w * 0.97):] = 0

    closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: List[Tuple[int, int, int, int]] = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < max(22, int(w * 0.024)) or bw > int(w * 0.24):
            continue
        if bh < max(10, int(h * 0.016)) or bh > int(h * 0.065):
            continue
        if (bw / float(max(1, bh))) < 1.5:
            continue
        roi = gray[y:y + bh, x:x + bw]
        if roi.size == 0 or float(np.max(roi)) < 95.0:
            continue
        boxes.append((int(x), int(y), int(bw), int(bh)))
    return boxes


class PersistentWinRtOcr:
    """상주 PowerShell WinRT Korean OCR 프로세스 (호출당 ~50~100ms, 메인 루프 비차단용)."""

    def __init__(self, lang: str = "ko") -> None:
        self.lang = lang
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._closed = False

    def _ensure_proc(self) -> Optional[subprocess.Popen[str]]:
        if self._closed:
            return None
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        ps_script = rf"""
$ProgressPreference = 'SilentlyContinue'
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime] | Out-Null
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq "AsTask" -and $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -like "IAsyncOperation*" }})[0]
function Await($WinRtTask, $ResultType) {{
  $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
  $netTask = $asTask.Invoke($null, @($WinRtTask))
  $netTask.Wait(-1) | Out-Null
  $netTask.Result
}}
$lang = [Windows.Globalization.Language]::new("{self.lang}")
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
if ($null -eq $engine) {{ $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }}
Write-Output "READY"
while (($lineIn = [Console]::In.ReadLine()) -ne $null) {{
  $imgPath = $lineIn.Trim()
  if (-not $imgPath) {{ Write-Output "[]"; continue }}
  try {{
    $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($imgPath)) ([Windows.Storage.StorageFile])
    $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $res = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    $items = @()
    foreach ($ln in $res.Lines) {{
      $x0 = ($ln.Words | ForEach-Object {{ $_.BoundingRect.X }} | Measure-Object -Minimum).Minimum
      $y0 = ($ln.Words | ForEach-Object {{ $_.BoundingRect.Y }} | Measure-Object -Minimum).Minimum
      $x1 = ($ln.Words | ForEach-Object {{ $_.BoundingRect.X + $_.BoundingRect.Width }} | Measure-Object -Maximum).Maximum
      $y1 = ($ln.Words | ForEach-Object {{ $_.BoundingRect.Y + $_.BoundingRect.Height }} | Measure-Object -Maximum).Maximum
      $items += @{{ text = $ln.Text; x = [int]$x0; y = [int]$y0; w = [int]($x1 - $x0); h = [int]($y1 - $y0) }}
    }}
    $stream.Dispose()
    $json = ConvertTo-Json -InputObject @($items) -Compress
    Write-Output $json
  }} catch {{
    Write-Output "[]"
  }}
}}
"""
        try:
            enc = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-EncodedCommand", enc],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                creationflags=creationflags,
            )
            assert proc.stdin is not None and proc.stdout is not None
            self._proc = proc
            if self._closed:
                proc.kill()
                return None
            for _ in range(12):
                ready = proc.stdout.readline()
                if not ready:
                    break
                if ready.strip() == "READY" and not self._closed:
                    return self._proc
            proc.kill()
        except Exception:
            pass
        return None

    def recognize_bgr(self, bgr: np.ndarray, upscale: float = 2.5) -> List[Dict[str, Any]]:
        """BGR 크롭 이미지를 (필요 시 확대) Windows WinRT OCR로 읽어 [{'text','x','y','w','h'}]를 반환합니다."""
        if bgr is None or bgr.size == 0 or self._closed:
            return []
        send_img = bgr
        scale = float(max(1.0, upscale))
        if scale > 1.01:
            send_img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        tmp_path = os.path.join(tempfile.gettempdir(), f"poe2_ocr_{os.getpid()}_{id(self)}.png")
        try:
            if not cv2.imwrite(tmp_path, send_img):
                return []
        except Exception:
            return []

        with self._lock:
            proc = self._ensure_proc()
            if proc is None or proc.stdin is None or proc.stdout is None:
                Path(tmp_path).unlink(missing_ok=True)
                return []
            try:
                proc.stdin.write(tmp_path + "\n")
                proc.stdin.flush()
                raw_line = proc.stdout.readline().strip()
                if not raw_line:
                    return []
                parsed = json.loads(raw_line)
                if isinstance(parsed, dict):
                    parsed = [parsed]
                if not isinstance(parsed, list):
                    return []
                out: List[Dict[str, Any]] = []
                for it in parsed:
                    if not isinstance(it, dict):
                        continue
                    txt = str(it.get("text") or "").strip()
                    if not txt:
                        continue
                    out.append({
                        "text": txt,
                        "x": int(round(float(it.get("x", 0)) / scale)),
                        "y": int(round(float(it.get("y", 0)) / scale)),
                        "w": max(1, int(round(float(it.get("w", 1)) / scale))),
                        "h": max(1, int(round(float(it.get("h", 1)) / scale))),
                    })
                return out
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                self._proc = None
                return []
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    def close(self) -> None:
        self._closed = True
        proc, self._proc = self._proc, None
        if proc is not None:
            proc.kill()
            proc.wait(timeout=0.20)


def parse_quest_and_zone_from_ocr_lines(lines: List[Dict[str, Any]], crop_h: int) -> Tuple[str, str]:
    """우측 상단 OCR 결과에서 (구역 이름, 퀘스트 목표)를 추출합니다."""
    zone_txt = ""
    quest_lines: List[str] = []
    for ln in sorted(lines, key=lambda x: int(x.get("y", 0))):
        t = str(ln.get("text") or "").strip()
        if not t:
            continue
        tn = normalize_ko_text(t)
        if "몬스터레벨" in tn or "서버" in tn or "리그" in tn or "무선" in tn:
            continue
        y = int(ln.get("y", 0))
        if y <= int(crop_h * 0.25) and not zone_txt and len(tn) >= 2:
            if not re.search(r"(?:^|\s)\d{1,3}$", t):
                zone_txt = t
        elif y >= int(crop_h * 0.42):
            quest_lines.append(t)
    return zone_txt, " ".join(quest_lines[:2]).strip()


class QuestGoalTracker:
    """클라이언트 로그 + 비동기 화면 OCR 기반 현재 구역/목적지 추적 및 맵 전환 상태 관리자."""

    def __init__(
        self,
        log_path: Optional[Path] = None,
        ocr_fn: Optional[Callable[[np.ndarray], List[Dict[str, Any]]]] = None,
        ocr_interval_sec: float = 1.8,
        enable_async_ocr: bool = True,
    ) -> None:
        self.log_path = log_path if log_path is not None else find_poe2_log_path()
        self.ocr_interval_sec = max(0.4, float(ocr_interval_sec))
        self.enable_async_ocr = bool(enable_async_ocr)
        self._ocr_engine: Optional[PersistentWinRtOcr] = None
        if ocr_fn is not None:
            self._ocr_fn = ocr_fn
        else:
            self._ocr_engine = PersistentWinRtOcr("ko")
            self._ocr_fn = lambda bgr: self._ocr_engine.recognize_bgr(bgr, upscale=2.5) if self._ocr_engine else []

        self._lock = threading.RLock()
        self._worker: Optional[threading.Thread] = None
        self._log_stamp = None
        self._log_zone: Optional[str] = None
        self._epoch = 0
        self._changed = False
        self._reference: Optional[np.ndarray] = None
        self._last_ocr_ts = -math.inf

        self.current_zone: str = ""
        self.quest_objective: str = ""
        self.visited_zones: List[str] = []
        self.goal_profile: Dict[str, Any] = build_goal_profile("", "", [])
        self.avoid_boxes: List[Dict[str, Any]] = []
        self.goal_points: List[Tuple[int, int, str]] = []
        self.matched_goal_text: str = ""

    def close(self) -> None:
        self.invalidate_frame()
        if self._ocr_engine is not None:
            self._ocr_engine.close()
        if self._worker is not None:
            self._worker.join(timeout=0.15)

    def invalidate_frame(self) -> None:
        with self._lock:
            self._epoch += 1
            self._last_ocr_ts = -math.inf
            self._reference = None
            self.avoid_boxes = []
            self.goal_points = []
            self.matched_goal_text = ""

    def _apply_zone_update(self, new_zone: Optional[str], new_quest: Optional[str]) -> None:
        z = str(new_zone or "").strip()
        if z and normalize_ko_text(z) != normalize_ko_text(self.current_zone):
            if self.current_zone and self.current_zone not in self.visited_zones:
                self.visited_zones.append(self.current_zone)
            self.current_zone = z
            self.quest_objective = ""
            self.invalidate_frame()
            self._changed = True
        if new_quest:
            self.quest_objective = new_quest.strip()
        self.goal_profile = build_goal_profile(self.current_zone, self.quest_objective, self.visited_zones)

    def _process_frame_ocr(self, img_bgr: np.ndarray, epoch: int) -> None:
        h, w = img_bgr.shape[:2]
        if h < 120 or w < 160:
            return
        local_zone, labels = _match_local_labels(img_bgr) if self._ocr_engine else ("", [])
        q_crop = img_bgr[int(h*0.03):int(h*0.36), int(w*0.72):]
        zone, quest = parse_quest_and_zone_from_ocr_lines(self._ocr_fn(q_crop), q_crop.shape[0])
        mx0, my0 = int(w*0.02), int(h*0.02)
        mid_crop = img_bgr[my0:int(h*0.80), mx0:int(w*0.96)]
        for line in self._ocr_fn(mid_crop) or []:
            lx, ly = mx0+int(line.get("x", 0)), my0+int(line.get("y", 0))
            if lx > int(w * 0.72) and ly < int(h * 0.38):
                continue
            labels.append(dict(line, x=lx, y=ly))
        if self._ocr_engine:
            for x, y, bw, bh in [b for b in extract_dark_label_boxes_bgr(img_bgr) if not (b[0] > int(w * 0.72) and b[1] < int(h * 0.38))][:8]:
                if any(abs(l["x"] - x) < 16 and abs(l["y"] - y) < 10 for l in labels):
                    continue
                crop = img_bgr[max(0, y-6):y+bh+6, max(0, x-6):x+bw+6]
                for ln in self._ocr_engine.recognize_bgr(crop, upscale=4.0):
                    labels.append(dict(ln, x=x, y=y, w=bw, h=bh))
        with self._lock:
            if self._epoch != epoch:
                return
            zone = local_zone or (zone if len(normalize_ko_text(zone)) >= 3 else "")
            self._apply_zone_update(self._log_zone or zone, quest)
            self.avoid_boxes = []
            self.goal_points = []
            accepted = []
            for line in labels:
                text = str(line.get("text") or "").strip()
                kind = classify_label_target(text, self.goal_profile)
                if kind == "neutral":
                    continue
                x, y = int(line["x"]), int(line["y"])
                bw, bh = int(line.get("w", 24)), int(line.get("h", 12))
                cx, cy = x+bw//2, y+bh//2
                if any(abs(cx-px) < max(12, pw//2) and abs(cy-py) < 10 for px, py, pw in accepted):
                    continue
                accepted.append((cx, cy, bw))
                if kind == "avoid":
                    self.avoid_boxes.append({"x": x, "y": y, "w": bw, "h": bh, "cx": cx, "cy": cy, "label": text})
                else:
                    self.goal_points.append((cx, cy, text))
            self._reference = img_bgr
            self.matched_goal_text = self.goal_points[0][2] if self.goal_points else ""

    def _same_label(self, frame: Optional[np.ndarray], cx: int, cy: int) -> bool:
        if frame is None or self._reference is None or frame.shape != self._reference.shape:
            return False
        patch = np.s_[max(0, cy-5):cy+6, max(0, cx-14):cx+15]
        return cv2.mean(cv2.absdiff(self._reference[patch], frame[patch]))[1] < 26

    def step(
        self,
        img_bgr: Optional[np.ndarray],
        now: Optional[float] = None,
        sync_ocr: bool = False,
    ) -> Dict[str, Any]:
        cur = time.time() if now is None else float(now)
        if self.log_path is not None:
            try:
                stat = self.log_path.stat()
                stamp = stat.st_size, stat.st_mtime_ns, stat.st_ino
            except OSError:
                stamp = None
            if stamp != self._log_stamp:
                prev = self._log_stamp
                appended = stamp and prev and stamp[2] == prev[2] and stamp[0] > prev[0]
                log_zone = read_latest_zone_from_log(self.log_path, since_byte=prev[0] if appended else 0)
                self._log_stamp = stamp
                with self._lock:
                    if log_zone or not appended:
                        self._log_zone = log_zone
                    if log_zone:
                        self._apply_zone_update(log_zone, None)
        with self._lock:
            if img_bgr is not None and cur - self._last_ocr_ts >= self.ocr_interval_sec:
                if sync_ocr:
                    self._process_frame_ocr(img_bgr, self._epoch)
                    self._last_ocr_ts = cur
                elif self.enable_async_ocr and (self._worker is None or not self._worker.is_alive()):
                    self._last_ocr_ts = cur
                    self._worker = threading.Thread(target=self._process_frame_ocr, args=(img_bgr, self._epoch), daemon=True)
                    self._worker.start()
            changed, self._changed = self._changed, False
            goals = [p for p in self.goal_points if self._same_label(img_bgr, p[0], p[1])]
            avoid = [dict(b) for b in self.avoid_boxes if self._same_label(img_bgr, b["cx"], b["cy"])]
            matched = goals[0][2] if goals else ""
            return {
                "zoneChanged": changed,
                "currentZone": self.current_zone,
                "questObjective": self.quest_objective,
                "goalProfile": dict(self.goal_profile),
                "avoidBoxes": avoid,
                "goalPoints": goals,
                "matchedGoalText": matched,
                "goalText": str(self.goal_profile.get("goalSummary") or ""),
            }
