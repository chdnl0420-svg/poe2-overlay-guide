"""Google AI Studio Gemini TTS 기반 POE2 실시간 한국어 AI 더빙 엔진.

외부 SDK 없이 Python 표준 라이브러리(urllib.request, wave, winsound)만 사용하며,
한 번 생성한 음성은 dub_cache/ 폴더에 영구 캐시하여 동일 대사 재등장 시
API 호출 없이 0ms 즉시 무료 재생합니다.
"""
from __future__ import annotations

import base64
import difflib
import hashlib
import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

try:
    import winsound
except ImportError:  # pragma: no cover - non-Windows fallback
    winsound = None  # type: ignore[assignment]

from data_loader import BASE_DIR

GEMINI_TTS_MODEL = "gemini-3.1-flash-tts-preview"
GEMINI_TTS_FALLBACK_MODELS: Tuple[str, ...] = (
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts",
)
GEMINI_TTS_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "{model}:generateContent?key={api_key}"
)

DEFAULT_SAMPLE_RATE = 24000
DEFAULT_CHANNELS = 1
DEFAULT_SAMPLE_WIDTH = 2  # 16-bit PCM
DEFAULT_DEDUP_WINDOW_SEC = 25.0
DEFAULT_SAME_SPEAKER_WINDOW_SEC = 8.0

DEFAULT_DUB_CACHE_DIR = BASE_DIR / "dub_cache"


def _normalize_dub_text(text: str) -> str:
    """중복 비교를 위해 공백·문장부호·대소문자를 정규화합니다."""
    return re.sub(r"[\s\W_]+", "", (text or "").lower())


def _texts_are_similar(norm_a: str, norm_b: str) -> bool:
    """두 정규화 대사가 동일하거나 앞 20자 일치·포함·높은 유사도(>=0.72)인지 판별합니다."""
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    if min(len(norm_a), len(norm_b)) < 10:
        return False
    if len(norm_a) >= 20 and len(norm_b) >= 20 and norm_a[:20] == norm_b[:20]:
        return True
    shorter, longer = (norm_a, norm_b) if len(norm_a) <= len(norm_b) else (norm_b, norm_a)
    if shorter in longer:
        return True
    return difflib.SequenceMatcher(None, norm_a, norm_b).ratio() >= 0.72

# 화자별 Gemini TTS 음성 매핑 키워드
# 주의: "여왕"이 "왕"을 포함하므로 여성 키워드를 남성/보스 키워드보다 먼저 검사합니다.
FEMALE_SPEAKER_KEYWORDS: Tuple[str, ...] = (
    "우나",
    "렌프리",
    "알바",
    "여왕",
    "여사제",
    "마녀",
    "사제",
    "수녀",
    "아살라",
    "자나",
    "릴리",
    "헬레나",
    "키라",
    "세르비",
    "여신",
    "공주",
    "부인",
    "소녀",
    "어머니",
)

MALE_BOSS_SPEAKER_KEYWORDS: Tuple[str, ...] = (
    "백작",
    "게오노르",
    "도리아니",
    "핀",
    "대장",
    "군주",
    "제왕",
    "왕",
    "포식자",
    "장군",
    "기사",
    "집행관",
    "심판관",
    "현자",
    "주교",
    "노인",
    "대장장이",
    "파괴자",
    "수호자",
)

# POE2 클라이언트 로그 접두사 (예: 2026/12/14 13:10:02 123456 8a1b2c [INFO Client 1234] )
_LOG_HEADER_RE = re.compile(
    r"^(?:\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}(?:\s+\S+)*?\s*)?"
    r"\[(?P<level>[A-Za-z]+)(?:\s+[^\]]*)?\]\s*"
)
_HANGUL_RE = re.compile(r"[가-힣]")
_URL_RE = re.compile(r"(?:https?://|www\.|\.[a-z]{2,4}/)", re.IGNORECASE)
_RATE_RE = re.compile(r"rate\s*=\s*(\d+)", re.IGNORECASE)

# 유저 채팅 채널 접두사: #전체, $거래, @귓속말, %파티, &길드
_USER_CHAT_PREFIXES = ("#", "$", "@", "%", "&")

# 시스템 메시지 필터 키워드
_SYSTEM_KEYWORDS: Tuple[str, ...] = (
    "입장했습니다",
    "진입했습니다",
    "레벨",
    "처치했습니다",
    "접속",
    "저장",
    "오류",
    "에러",
    "사망했습니다",
    "부활했습니다",
    "완료했습니다",
    "획득했습니다",
    "연결이 끊",
    "서버와의 연결",
    "인스턴스",
    "업데이트",
    "다운로드",
    "패치",
    "초대했습니다",
    "추방했습니다",
    "거래가 완료",
    "거래가 취소",
)


def select_voice_for_speaker(speaker: str) -> str:
    """화자 이름에 따라 가장 어울리는 Gemini TTS 음성을 선택합니다.

    - 여성 NPC 키워드 -> "Kore"
    - 남성/보스 키워드 -> "Charon"
    - 기본 내레이션/기타 -> "Puck"
    """
    name = (speaker or "").strip()
    if not name:
        return "Puck"
    for kw in FEMALE_SPEAKER_KEYWORDS:
        if kw in name:
            return "Kore"
    for kw in MALE_BOSS_SPEAKER_KEYWORDS:
        if kw in name:
            return "Charon"
    return "Puck"


def extract_npc_dialogue(log_line: str) -> Optional[Tuple[str, str]]:
    """KakaoClient.txt 로그 한 줄에서 NPC/보스 한국어 대사만 추출합니다.

    유저 채팅(#, $, @, %, &), 시스템 메시지, URL, 4자 미만 또는 숫자/기호만 있는 줄은
    모두 제외하고 (화자, 대사) 튜플 또는 None을 반환합니다.
    """
    if not log_line or not isinstance(log_line, str):
        return None

    raw = log_line.strip()
    if not raw:
        return None

    body = raw
    m = _LOG_HEADER_RE.match(raw)
    if m:
        level = m.group("level").upper()
        if level != "INFO":
            return None
        body = raw[m.end() :].strip()

    if not body:
        return None

    # POE2 시스템 메시지는 로그 헤더 바로 뒤에 ":"가 붙습니다.
    if body.startswith(":"):
        return None

    # 유저 채팅(#전체, $거래, @귓속말, %파티, &길드) 100% 차단
    if body[0] in _USER_CHAT_PREFIXES:
        return None

    # URL 포함 라인 제외
    if _URL_RE.search(body):
        return None

    # "화자: 대사" 분리
    sep_idx = body.find(":")
    if sep_idx == -1:
        sep_idx = body.find("：")
    if sep_idx <= 0:
        return None

    speaker = body[:sep_idx].strip()
    dialogue = body[sep_idx + 1 :].strip()

    if not speaker or not dialogue:
        return None

    # 화자 유효성 검사 (길드 태그/시스템 태그/채팅 기호 제외, 한국어 포함 필수)
    if speaker[0] in _USER_CHAT_PREFIXES or speaker[0] in ("[", "<", "/"):
        return None
    if len(speaker) > 40:
        return None
    if not _HANGUL_RE.search(speaker):
        return None

    # 대사 길이 및 내용 유효성 검사:
    # 짧은 몬스터 전투 기합('먹이가 되어라!', '가만히 있어!', '굉장하구나!', '죽어라!')은 제외하고
    # 스토리성 있는 NPC·보스 문장 대사(전체 12자 이상, 공백·기호 제외 실질 10자 이상, 3어절 이상)만 추출합니다.
    if len(dialogue) < 12:
        return None
    if not _HANGUL_RE.search(dialogue):
        return None
    meaningful = re.sub(r"[\s\W_]+", "", dialogue)
    if len(meaningful) < 10:
        return None
    if len(dialogue.split()) <= 2:
        return None

    # 시스템 메시지 키워드 제외
    for kw in _SYSTEM_KEYWORDS:
        if kw in body:
            return None

    return (speaker, dialogue)


def parse_pcm_sample_rate(mime_type: str, default: int = DEFAULT_SAMPLE_RATE) -> int:
    """MIME 타입 문자열(예: audio/L16;rate=24000)에서 샘플레이트를 추출합니다."""
    if not mime_type:
        return default
    m = _RATE_RE.search(mime_type)
    if not m:
        return default
    try:
        rate = int(m.group(1))
        return rate if 8000 <= rate <= 96000 else default
    except ValueError:
        return default


def pcm_to_wav_bytes(
    pcm_data: bytes,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
    sample_width: int = DEFAULT_SAMPLE_WIDTH,
) -> bytes:
    """16-bit mono 24kHz Raw PCM 데이터를 유효한 RIFF/WAVE 바이트로 변환합니다.

    이미 유효한 RIFF/WAVE 헤더를 가진 데이터라면 그대로 반환합니다.
    """
    if len(pcm_data) >= 12 and pcm_data[:4] == b"RIFF" and pcm_data[8:12] == b"WAVE":
        return pcm_data

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


def build_cache_path(cache_dir: Path, voice_name: str, text: str) -> Path:
    """음성 이름과 대사 텍스트로 영구 캐시 .wav 파일 경로를 생성합니다."""
    digest = hashlib.sha1(f"{voice_name}:{text}".encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{digest}.wav"


def _format_dubbing_error(exc: Exception) -> str:
    """사용자에게 보여줄 간결한 한국어 오류 사유 문자열을 만듭니다 (API 키는 절대 미포함)."""
    if isinstance(exc, urllib.error.HTTPError):
        code = exc.code
        if code == 429:
            return "HTTP 429 할당량 초과"
        if code in (400, 401, 403):
            return f"HTTP {code} API 키/권한 오류"
        if code == 404:
            return "HTTP 404 모델 미지원"
        return f"HTTP {code}"
    if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
        return "응답 시간 초과(Timeout)"
    if isinstance(exc, urllib.error.URLError):
        return "네트워크 연결 실패"
    return type(exc).__name__


def synthesize_windows_sapi_wav(
    text: str,
    out_path: Path,
    timeout_sec: float = 12.0,
) -> Optional[Path]:
    """Windows 내장 한국어 TTS(System.Speech / SAPI)로 .wav 폴백 음성을 생성합니다.

    Gemini TTS가 할당량 초과(429)·오프라인·시간 초과 등으로 실패했을 때만 호출됩니다.
    대사와 경로는 PowerShell 인자 인젝션을 막기 위해 환경 변수로 전달합니다.
    """
    if sys.platform != "win32":
        return None
    clean_text = (text or "").strip()
    if not clean_text:
        return None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$ko = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'ko*' } | Select-Object -First 1; "
        "if ($ko) { $s.SelectVoice($ko.VoiceInfo.Name) }; "
        "$s.SetOutputToWaveFile($env:POE2_SAPI_OUT); "
        "$s.Speak($env:POE2_SAPI_TEXT); "
        "$s.Dispose();"
    )
    env = os.environ.copy()
    env["POE2_SAPI_TEXT"] = clean_text
    env["POE2_SAPI_OUT"] = str(out_path.resolve())
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
            env=env,
            capture_output=True,
            timeout=timeout_sec,
            creationflags=creationflags,
        )
        if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 44:
            return out_path
    except Exception:
        pass
    return None


def request_gemini_tts_wav(
    api_key: str,
    text: str,
    voice_name: str,
    speaker: str = "",
    timeout_sec: float = 30.0,
    model: str = GEMINI_TTS_MODEL,
) -> bytes:
    """Google AI Studio Gemini TTS API를 호출해 유효한 WAV 바이트를 반환합니다."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise ValueError("Google AI Studio API 키가 비어 있습니다.")

    if speaker:
        prompt = (
            f"다크 판타지 RPG 게임 캐릭터 '{speaker}'의 한국어 대사를 "
            f"자연스럽고 몰입감 있는 성우 연기 톤으로 읽어주세요. 대사만 말하세요:\n{text}"
        )
    else:
        prompt = (
            "다크 판타지 RPG 게임의 한국어 대사를 자연스러운 성우 연기 톤으로 "
            f"읽어주세요. 대사만 말하세요:\n{text}"
        )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": voice_name,
                    }
                }
            },
        },
    }

    encoded_key = urllib.parse.quote(clean_key, safe="")
    encoded_model = urllib.parse.quote(model or GEMINI_TTS_MODEL, safe="")
    url = GEMINI_TTS_ENDPOINT_TEMPLATE.format(model=encoded_model, api_key=encoded_key)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw_json = resp.read().decode("utf-8")

    data = json.loads(raw_json)
    candidates = data.get("candidates") or []
    for cand in candidates:
        parts = (cand.get("content") or {}).get("parts") or []
        for part in parts:
            inline = part.get("inlineData") or part.get("inline_data")
            if not isinstance(inline, dict):
                continue
            b64_audio = inline.get("data")
            if not b64_audio:
                continue
            mime_type = str(inline.get("mimeType") or inline.get("mime_type") or "")
            audio_bytes = base64.b64decode(b64_audio)
            if "wav" in mime_type.lower() and audio_bytes[:4] == b"RIFF":
                return audio_bytes
            sample_rate = parse_pcm_sample_rate(mime_type, default=DEFAULT_SAMPLE_RATE)
            return pcm_to_wav_bytes(audio_bytes, sample_rate=sample_rate)

    raise RuntimeError("Gemini TTS 응답에서 오디오 데이터를 찾지 못했습니다.")


class KoreanDubbingEngine:
    """실시간 로그 NPC 대사를 백그라운드에서 순차적으로 한국어 AI 더빙 재생하는 엔진."""

    def __init__(
        self,
        enabled: bool = False,
        api_key: str = "",
        cache_dir: Optional[Path] = None,
        max_queue_size: int = 3,
        play_audio: bool = True,
        timeout_sec: float = 30.0,
        on_status: Optional[Callable[[str], None]] = None,
        models: Sequence[str] = GEMINI_TTS_FALLBACK_MODELS,
        sapi_fallback: bool = True,
        dedup_window_sec: float = DEFAULT_DEDUP_WINDOW_SEC,
        same_speaker_window_sec: float = DEFAULT_SAME_SPEAKER_WINDOW_SEC,
    ) -> None:
        self._lock = threading.Lock()
        self._play_lock = threading.Lock()
        self._enabled = bool(enabled)
        self._api_key = (api_key or "").strip()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_DUB_CACHE_DIR
        self._max_queue_size = max(1, int(max_queue_size))
        self._play_audio = bool(play_audio)
        self._timeout_sec = float(timeout_sec)
        self._on_status = on_status
        self._models: Tuple[str, ...] = tuple(models) or GEMINI_TTS_FALLBACK_MODELS
        self._sapi_fallback = bool(sapi_fallback)
        self._dedup_window_sec = max(0.0, float(dedup_window_sec))
        self._same_speaker_window_sec = max(0.0, float(same_speaker_window_sec))

        # (monotonic_ts, norm_speaker, norm_text, source)
        self._recent_utterances: List[Tuple[float, str, str, str]] = []
        self._active_speaker: str = ""
        self._queued_speakers: List[str] = []

        self._queue: queue.Queue[Optional[Tuple[str, str]]] = queue.Queue(
            maxsize=self._max_queue_size
        )
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._start_worker()

    def _start_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="KoreanDubbingWorker",
            daemon=True,
        )
        self._worker.start()

    def _emit_status(self, message: str) -> None:
        cb = self._on_status
        if cb is not None:
            try:
                cb(message)
            except Exception:
                pass

    def set_config(self, enabled: bool, api_key: str) -> None:
        """더빙 활성화 여부와 Google AI Studio API 키를 런타임에 갱신합니다."""
        with self._lock:
            self._enabled = bool(enabled)
            self._api_key = (api_key or "").strip()
        if self._enabled and self._api_key:
            self._start_worker()

    def _is_duplicate_locked(
        self,
        now: float,
        norm_speaker: str,
        norm_text: str,
        source: str,
    ) -> bool:
        """최근 25초 동일/유사 대사 및 최근 8초 동일 화자 교차경로·중복 발화를 차단합니다."""
        keep_horizon = max(self._dedup_window_sec, self._same_speaker_window_sec)
        if keep_horizon <= 0.0:
            return False

        self._recent_utterances = [
            entry for entry in self._recent_utterances if (now - entry[0]) <= keep_horizon
        ]

        curr_has_ko = bool(_HANGUL_RE.search(norm_text))
        for ts, prev_speaker, prev_text, prev_source in self._recent_utterances:
            age = now - ts
            # 1) 최근 25초 이내 동일/유사 텍스트 중복 차단
            if self._dedup_window_sec > 0.0 and age <= self._dedup_window_sec:
                if _texts_are_similar(norm_text, prev_text):
                    return True
            # 2) 최근 8초 이내 동일 화자 교차경로·중복 발화 차단:
            #    - 한쪽이 영어 원문(비한글), 다른 한쪽이 한글 번역본인 교차경로(log <-> npc_popup) 이중 발화 차단
            #    - 둘 다 한글이지만 유사도 >= 0.55인 유사 문장 재발화 차단
            #    - 둘 다 한글이면서 완전히 다른 새 대사(유사도 < 0.55)는 연속 대사('계속' 등)이므로 정상 재생 허용!
            if (
                self._same_speaker_window_sec > 0.0
                and age <= self._same_speaker_window_sec
                and norm_speaker
                and prev_speaker == norm_speaker
            ):
                prev_has_ko = bool(_HANGUL_RE.search(prev_text))
                if source != prev_source and curr_has_ko != prev_has_ko:
                    return True
                if min(len(norm_text), len(prev_text)) >= 6:
                    if difflib.SequenceMatcher(None, norm_text, prev_text).ratio() >= 0.55:
                        return True
        return False

    def _enqueue(
        self,
        speaker: str,
        dialogue: str,
        source: str = "log",
        bypass_dedup: bool = False,
    ) -> bool:
        """최대 3개 대기 큐에 대사를 추가합니다. 중복 대사/화자는 즉시 드롭합니다."""
        clean_speaker = (speaker or "").strip()
        clean_dialogue = (dialogue or "").strip()
        if not clean_dialogue:
            return False

        norm_speaker = _normalize_dub_text(clean_speaker)
        norm_text = _normalize_dub_text(clean_dialogue)
        now = time.monotonic()

        with self._lock:
            if not bypass_dedup and self._is_duplicate_locked(now, norm_speaker, norm_text, source):
                return False
            if not bypass_dedup:
                self._recent_utterances.append((now, norm_speaker, norm_text, source))
            self._queued_speakers.append(norm_speaker)

        self._start_worker()
        item = (clean_speaker, clean_dialogue)
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            try:
                dropped = self._queue.get_nowait()
                self._queue.task_done()
                if dropped is not None:
                    with self._lock:
                        dropped_spk = _normalize_dub_text(dropped[0])
                        if dropped_spk in self._queued_speakers:
                            self._queued_speakers.remove(dropped_spk)
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
                return True
            except queue.Full:
                with self._lock:
                    if norm_speaker in self._queued_speakers:
                        self._queued_speakers.remove(norm_speaker)
                return False

    def on_log_line(self, line: str) -> bool:
        """KakaoClient.txt 로그 한 줄을 받아 NPC 대사이면 더빙 큐에 넣습니다."""
        with self._lock:
            enabled = self._enabled
            api_key = self._api_key
        if not enabled or not api_key:
            return False

        extracted = extract_npc_dialogue(line)
        if extracted is None:
            return False

        speaker, dialogue = extracted
        return self._enqueue(speaker, dialogue, source="log")

    def test_speak(self, text: str, speaker: str = "안내") -> bool:
        """설정 화면 등에서 테스트 대사를 즉시 더빙 재생 큐에 넣습니다."""
        clean_text = (text or "").strip()
        with self._lock:
            api_key = self._api_key
        if not api_key or not clean_text:
            return False
        return self._enqueue(speaker, clean_text, source="test", bypass_dedup=True)

    def speak_dialogue(self, speaker: str, text: str, source: str = "npc_popup") -> bool:
        """이미 추출·번역된 NPC 대화창 대사를 길이 필터 없이 즉시 성우 매핑·캐시·재생 큐에 넣습니다."""
        clean_text = (text or "").strip()
        with self._lock:
            enabled = self._enabled
            api_key = self._api_key
        if not enabled or not api_key or not clean_text:
            return False
        return self._enqueue((speaker or "NPC").strip() or "NPC", clean_text, source=source)

    def synthesize_to_cache(self, text: str, speaker: str = "") -> Optional[Path]:
        """캐시를 우선 확인하고, 없을 때만 Gemini TTS(폴백 체인 + Windows SAPI 폴백)로 .wav를 생성합니다."""
        clean_text = (text or "").strip()
        if not clean_text:
            return None

        with self._lock:
            api_key = self._api_key
        if not api_key:
            return None

        voice_name = select_voice_for_speaker(speaker)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = build_cache_path(self.cache_dir, voice_name, clean_text)

        # 영구 캐시 히트: API 호출 0회, 0ms 즉시 반환
        if cache_path.exists() and cache_path.stat().st_size > 44:
            self._emit_status(f"🔊 캐시 즉시 재생: {speaker or '안내'}")
            return cache_path

        self._emit_status("⏳ 음성 생성 중...")
        last_error_reason = "알 수 없는 오류"
        for model_name in self._models:
            try:
                wav_bytes = request_gemini_tts_wav(
                    api_key=api_key,
                    text=clean_text,
                    voice_name=voice_name,
                    speaker=speaker,
                    timeout_sec=self._timeout_sec,
                    model=model_name,
                )
                tmp_path = cache_path.with_suffix(".wav.tmp")
                tmp_path.write_bytes(wav_bytes)
                os.replace(tmp_path, cache_path)
                self._emit_status(f"🔊 재생 중 (Gemini TTS · {voice_name})")
                return cache_path
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                TimeoutError,
                ValueError,
                RuntimeError,
                OSError,
            ) as exc:
                last_error_reason = _format_dubbing_error(exc)
                # API 키 자체가 틀린 400/401/403은 다른 모델로 재시도해도 동일하므로 즉시 중단
                if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403):
                    break

        # Gemini 전체 실패 시 Windows 내장 한국어 SAPI 음성으로 자동 폴백 (영구 Gemini 캐시는 오염시키지 않음)
        if self._sapi_fallback:
            fallback_path = synthesize_windows_sapi_wav(
                clean_text,
                self.cache_dir / "_sapi_fallback.wav",
            )
            if fallback_path is not None:
                self._emit_status(f"⚠ Gemini 오류({last_error_reason}) → Windows 기본 한국어 음성 재생")
                return fallback_path

        self._emit_status(f"⚠ 더빙 오류: {last_error_reason}")
        return None

    def _play_wav_file(self, wav_path: Path) -> None:
        if not self._play_audio or winsound is None:
            return
        with self._play_lock:
            try:
                flags = winsound.SND_FILENAME | getattr(winsound, "SND_NODEFAULT", 0)
                winsound.PlaySound(str(wav_path.resolve()), flags)
            except Exception as exc:
                self._emit_status(f"⚠ 오디오 재생 오류: {type(exc).__name__}")

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if item is None:
                self._queue.task_done()
                break

            speaker, dialogue = item
            norm_speaker = _normalize_dub_text(speaker)
            with self._lock:
                if norm_speaker in self._queued_speakers:
                    self._queued_speakers.remove(norm_speaker)
                self._active_speaker = norm_speaker
            try:
                if not self._stop_event.is_set():
                    wav_path = self.synthesize_to_cache(dialogue, speaker=speaker)
                    if wav_path is not None and not self._stop_event.is_set():
                        self._play_wav_file(wav_path)
            except Exception:
                pass
            finally:
                with self._lock:
                    if self._active_speaker == norm_speaker:
                        self._active_speaker = ""
                self._queue.task_done()

    def wait_until_idle(self, timeout_sec: float = 5.0) -> bool:
        """테스트 및 종료 시 대기 중인 큐 작업이 모두 끝날 때까지 기다립니다."""
        done = threading.Event()

        def _join() -> None:
            self._queue.join()
            done.set()

        t = threading.Thread(target=_join, daemon=True)
        t.start()
        return done.wait(timeout=timeout_sec)

    def stop(self) -> None:
        """워커 스레드와 대기 큐, 현재 재생 중인 오디오를 안전하게 중지합니다."""
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

        if self._play_audio and winsound is not None:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass

        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
