from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Mapping, Optional, Tuple
import urllib.error
import urllib.request
import wave

GEMINI_FREE_TTS_MODEL = "gemini-3.8-flash-lite-tts"
GEMINI_INTERACTIONS_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions"
ALLOWED_DIALOGUE_SOURCES = frozenset({"log", "npc_popup"})
DEFAULT_GEMINI_TIMEOUT_SEC = 15.0
DEFAULT_RATE_LIMIT_COOLDOWN_SEC = 60
MAX_RATE_LIMIT_COOLDOWN_SEC = 3600
MAX_DIALOGUE_LENGTH = 400
MAX_AUDIO_RESPONSE_BYTES = 16 * 1024 * 1024

_HANGUL_RE = re.compile(r"[가-힣]")
_CLEAN_SPEAKER_RE = re.compile(r"^[가-힣\s·'’\-]{1,40}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_USER_CHAT_PREFIXES = ("#", "$", "@", "%", "&")

_BLOCKED_SPEAKERS = frozenset(
    {
        "안내",
        "시스템",
        "알림",
        "테스트",
        "유저",
        "사용자",
        "플레이어",
        "관리자",
        "운영자",
        "공지",
        "경고",
        "오류",
    }
)

_BLOCKED_SYSTEM_KEYWORDS: Tuple[str, ...] = (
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

_BLOCKED_TEXT_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:https?://|www\.|[a-z0-9-]+\.(?:com|net|org|kr|io|dev|gg|co)/)", re.IGNORECASE),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"(?:^|\s)@[A-Za-z0-9_가-힣.-]+"),
    re.compile(r"[A-Za-z]:\\|\\\\[A-Za-z0-9_.-]+\\|(?:^|\s)/(?:Users|home|etc|tmp|var)/|%[A-Za-z0-9_]+%"),
    re.compile(r"AIza[0-9A-Za-z_-]{10,}|sk-[0-9A-Za-z_-]{8,}|Bearer\s+\S+", re.IGNORECASE),
    re.compile(r"\b(?:api[_-]?key|access[_-]?token|secret|password|passwd|auth[_-]?token)\b", re.IGNORECASE),
    re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    re.compile(r"\[(?:INFO|WARN|ERROR|DEBUG)\b|\bClient\s+\d+\b", re.IGNORECASE),
    re.compile(
        r"\b(?:user|account|player|char|character|client|session|member|uid|uuid|id|acct|guild)"
        r"[_-]?(?:id|name|key|num|no)?\s*[:=#]\s*\S+",
        re.IGNORECASE,
    ),
    re.compile(r"\b[A-Za-z]+_[A-Za-z0-9_]+\b"),
    re.compile(r"\b0x[0-9a-fA-F]{4,}\b"),
    re.compile(r"\b(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{6,}\b"),
    re.compile(r"\d{5,}|\d{2,4}-\d{3,4}-\d{4}"),
    re.compile(r"\b(?:test|testing|dummy|sample|debug|mock|custom|lorem|asdf|qwerty)\b", re.IGNORECASE),
    re.compile(r"테스트|더미|샘플|디버그|커스텀"),
)


class _RedirectBlockedError(Exception):
    pass


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise _RedirectBlockedError()


@dataclass(frozen=True)
class GeminiHttpResult:
    ok: bool
    wav_bytes: Optional[bytes]
    reason: str
    verified_free: bool
    retry_after_seconds: int = 0
    http_status: Optional[int] = None


def build_no_redirect_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_NoRedirectHandler())


def check_dialogue_eligibility(speaker: str, text: str, source: str) -> Tuple[bool, str]:
    normalized_source = (source or "").strip().lower()
    if normalized_source == "test":
        return (False, "test_speak")
    if normalized_source not in ALLOWED_DIALOGUE_SOURCES:
        return (False, "source_not_permitted")

    clean_speaker = (speaker or "").strip()
    clean_text = (text or "").strip()

    if not clean_speaker or clean_speaker in _BLOCKED_SPEAKERS:
        return (False, "dialogue_not_clean")
    if clean_speaker[0] in _USER_CHAT_PREFIXES or not _CLEAN_SPEAKER_RE.match(clean_speaker):
        return (False, "dialogue_not_clean")
    if not _HANGUL_RE.search(clean_speaker):
        return (False, "dialogue_not_clean")

    if not clean_text or len(clean_text) > MAX_DIALOGUE_LENGTH:
        return (False, "dialogue_not_clean")
    if clean_text[0] in _USER_CHAT_PREFIXES or _CONTROL_CHAR_RE.search(clean_text):
        return (False, "dialogue_not_clean")
    if len(_HANGUL_RE.findall(clean_text)) < 2:
        return (False, "dialogue_not_clean")

    for kw in _BLOCKED_SYSTEM_KEYWORDS:
        if kw in clean_text:
            return (False, "dialogue_not_clean")
    for pattern in _BLOCKED_TEXT_PATTERNS:
        if pattern.search(clean_text) or pattern.search(clean_speaker):
            return (False, "dialogue_not_clean")

    return (True, "ok")


def resolve_verified_free_tts_key(model: str = GEMINI_FREE_TTS_MODEL) -> Optional[str]:
    try:
        provider = importlib.import_module("gemini_free_tier")
    except Exception:
        return None
    getter = getattr(provider, "verified_free_tts_key", None)
    if not callable(getter):
        return None
    try:
        key = getter(model)
    except Exception:
        return None
    if not isinstance(key, str):
        return None
    cleaned = key.strip()
    return cleaned if cleaned else None


def is_valid_wav_bytes(data: bytes) -> bool:
    if not isinstance(data, (bytes, bytearray)) or len(data) <= 44:
        return False
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return False
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            frame_rate = wf.getframerate()
            frame_count = wf.getnframes()
            if channels <= 0 or sample_width <= 0 or frame_rate <= 0 or frame_count <= 0:
                return False
            frames = wf.readframes(frame_count)
            expected = frame_count * channels * sample_width
            return expected > 0 and len(frames) == expected
    except (wave.Error, EOFError, ValueError, OSError):
        return False


def is_valid_wav_file(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
        if size <= 44 or size > MAX_AUDIO_RESPONSE_BYTES:
            return False
        return is_valid_wav_bytes(path.read_bytes())
    except OSError:
        return False


def build_gemini_cache_path(cache_dir: Path, model: str, voice_name: str, text: str) -> Path:
    key = f"gemini-free\0{model}\0{voice_name}\0{text}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return Path(cache_dir) / "gemini_free" / f"{digest}.wav"


def write_wav_atomically(path: Path, wav_bytes: bytes) -> bool:
    if not is_valid_wav_bytes(wav_bytes):
        return False
    tmp_path: Optional[Path] = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(wav_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
        return True
    except OSError:
        return False
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def build_interactions_tts_payload(text: str, voice_name: str) -> dict[str, Any]:
    return {
        "model": GEMINI_FREE_TTS_MODEL,
        "input": [
            {
                "type": "user_input",
                "content": [
                    {
                        "type": "text",
                        "text": text,
                    }
                ],
            }
        ],
        "generation_config": {
            "speech_config": [
                {
                    "voice": voice_name,
                }
            ],
        },
        "response_format": {
            "type": "audio",
            "mime_type": "audio/wav",
        },
        "stream": False,
    }


def _header_value(headers: Any, name: str) -> Optional[str]:
    if headers is None:
        return None
    if hasattr(headers, "get"):
        direct = headers.get(name)
        if direct is not None:
            return str(direct)
        if isinstance(headers, Mapping):
            target = name.lower()
            for key, val in headers.items():
                if str(key).lower() == target and val is not None:
                    return str(val)
    return None


def parse_retry_after_seconds(
    headers: Any,
    now_utc: Optional[datetime] = None,
) -> int:
    raw = _header_value(headers, "Retry-After")
    if not raw:
        return DEFAULT_RATE_LIMIT_COOLDOWN_SEC
    value = raw.strip()
    if not value:
        return DEFAULT_RATE_LIMIT_COOLDOWN_SEC
    try:
        numeric = float(value)
        if math.isfinite(numeric) and numeric > 0:
            return min(MAX_RATE_LIMIT_COOLDOWN_SEC, max(1, int(math.ceil(numeric))))
        return DEFAULT_RATE_LIMIT_COOLDOWN_SEC
    except ValueError:
        pass
    try:
        parsed_dt = parsedate_to_datetime(value)
        if parsed_dt.tzinfo is None:
            parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
        else:
            parsed_dt = parsed_dt.astimezone(timezone.utc)
        reference = now_utc if now_utc is not None else datetime.now(timezone.utc)
        delta = (parsed_dt - reference).total_seconds()
        if delta > 0:
            return min(MAX_RATE_LIMIT_COOLDOWN_SEC, max(1, int(math.ceil(delta))))
    except (TypeError, ValueError, OverflowError):
        pass
    return DEFAULT_RATE_LIMIT_COOLDOWN_SEC


def _extract_audio_b64_from_item(item: Any) -> Optional[str]:
    if not isinstance(item, dict):
        return None
    item_type = str(item.get("type") or "").lower()
    mime_type = str(item.get("mime_type") or item.get("mimeType") or "").lower()
    if isinstance(item.get("data"), str) and (item_type == "audio" or mime_type.startswith("audio/")):
        return item["data"]
    nested_audio = item.get("audio")
    if isinstance(nested_audio, dict) and isinstance(nested_audio.get("data"), str):
        return nested_audio["data"]
    return None


def _extract_wav_from_response(body: bytes, content_type: str) -> Tuple[Optional[bytes], str]:
    if not body or len(body) > MAX_AUDIO_RESPONSE_BYTES:
        return (None, "invalid_response")

    lower_ct = (content_type or "").lower()
    if "audio/wav" in lower_ct or "audio/x-wav" in lower_ct or "audio/wave" in lower_ct or body[:4] == b"RIFF":
        if is_valid_wav_bytes(body):
            return (body, "ok")
        return (None, "invalid_wav")

    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return (None, "invalid_response")

    if not isinstance(payload, dict):
        return (None, "invalid_response")

    b64_audio: Optional[str] = None
    output_audio = payload.get("output_audio")
    if isinstance(output_audio, dict) and isinstance(output_audio.get("data"), str):
        b64_audio = output_audio["data"]

    if b64_audio is None:
        outputs = payload.get("outputs")
        if isinstance(outputs, list):
            for entry in outputs:
                b64_audio = _extract_audio_b64_from_item(entry)
                if b64_audio:
                    break

    if b64_audio is None:
        steps = payload.get("steps")
        if isinstance(steps, list):
            for step in steps:
                if not isinstance(step, dict):
                    continue
                contents = step.get("content")
                if not isinstance(contents, list):
                    continue
                for entry in contents:
                    b64_audio = _extract_audio_b64_from_item(entry)
                    if b64_audio:
                        break
                if b64_audio:
                    break

    if not b64_audio:
        return (None, "invalid_response")

    try:
        decoded = base64.b64decode(b64_audio, validate=True)
    except Exception:
        return (None, "invalid_wav")

    if not is_valid_wav_bytes(decoded):
        return (None, "invalid_wav")
    return (decoded, "ok")


def _is_cancelled(should_cancel: Optional[Callable[[], bool]]) -> bool:
    if should_cancel is None:
        return False
    try:
        return bool(should_cancel())
    except Exception:
        return True


def request_gemini_free_tts_wav(
    text: str,
    voice_name: str,
    timeout_sec: float = DEFAULT_GEMINI_TIMEOUT_SEC,
    opener_factory: Optional[Callable[[], Any]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> GeminiHttpResult:
    if _is_cancelled(should_cancel):
        return GeminiHttpResult(
            ok=False,
            wav_bytes=None,
            reason="cancelled",
            verified_free=False,
        )

    verified_key = resolve_verified_free_tts_key(GEMINI_FREE_TTS_MODEL)
    if _is_cancelled(should_cancel):
        return GeminiHttpResult(
            ok=False,
            wav_bytes=None,
            reason="cancelled",
            verified_free=bool(verified_key),
        )
    if not verified_key:
        return GeminiHttpResult(
            ok=False,
            wav_bytes=None,
            reason="unverified_free",
            verified_free=False,
        )

    payload = build_interactions_tts_payload(text=text, voice_name=voice_name)
    encoded_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        GEMINI_INTERACTIONS_ENDPOINT,
        data=encoded_body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, audio/wav",
            "x-goog-api-key": verified_key,
        },
        method="POST",
    )

    opener = opener_factory() if opener_factory is not None else build_no_redirect_opener()
    if _is_cancelled(should_cancel):
        return GeminiHttpResult(
            ok=False,
            wav_bytes=None,
            reason="cancelled",
            verified_free=True,
        )
    try:
        with opener.open(req, timeout=float(timeout_sec)) as resp:
            status = getattr(resp, "status", None)
            if status is None and hasattr(resp, "getcode"):
                status = resp.getcode()
            resp_headers = getattr(resp, "headers", None)
            if status is not None and 300 <= int(status) < 400:
                return GeminiHttpResult(
                    ok=False,
                    wav_bytes=None,
                    reason="redirect_blocked",
                    verified_free=True,
                    http_status=int(status),
                )
            if status is not None and int(status) == 429:
                return GeminiHttpResult(
                    ok=False,
                    wav_bytes=None,
                    reason="rate_limited",
                    verified_free=True,
                    retry_after_seconds=parse_retry_after_seconds(resp_headers),
                    http_status=429,
                )
            if status is not None and not (200 <= int(status) < 300):
                return GeminiHttpResult(
                    ok=False,
                    wav_bytes=None,
                    reason="http_error",
                    verified_free=True,
                    http_status=int(status),
                )
            raw_body = resp.read(MAX_AUDIO_RESPONSE_BYTES + 1)
            content_type = _header_value(resp_headers, "Content-Type") or ""
    except _RedirectBlockedError:
        return GeminiHttpResult(
            ok=False,
            wav_bytes=None,
            reason="redirect_blocked",
            verified_free=True,
        )
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        exc_headers = getattr(exc, "headers", None)
        try:
            exc.close()
        except Exception:
            pass
        if 300 <= code < 400:
            return GeminiHttpResult(
                ok=False,
                wav_bytes=None,
                reason="redirect_blocked",
                verified_free=True,
                http_status=code,
            )
        if code == 429:
            return GeminiHttpResult(
                ok=False,
                wav_bytes=None,
                reason="rate_limited",
                verified_free=True,
                retry_after_seconds=parse_retry_after_seconds(exc_headers),
                http_status=429,
            )
        return GeminiHttpResult(
            ok=False,
            wav_bytes=None,
            reason="http_error",
            verified_free=True,
            http_status=code,
        )
    except TimeoutError:
        return GeminiHttpResult(
            ok=False,
            wav_bytes=None,
            reason="timeout",
            verified_free=True,
        )
    except urllib.error.URLError as exc:
        if isinstance(getattr(exc, "reason", None), TimeoutError):
            return GeminiHttpResult(
                ok=False,
                wav_bytes=None,
                reason="timeout",
                verified_free=True,
            )
        return GeminiHttpResult(
            ok=False,
            wav_bytes=None,
            reason="network_error",
            verified_free=True,
        )
    except OSError:
        return GeminiHttpResult(
            ok=False,
            wav_bytes=None,
            reason="network_error",
            verified_free=True,
        )
    except Exception:
        return GeminiHttpResult(
            ok=False,
            wav_bytes=None,
            reason="request_failed",
            verified_free=True,
        )

    wav_bytes, parse_reason = _extract_wav_from_response(raw_body, content_type)
    if wav_bytes is None:
        return GeminiHttpResult(
            ok=False,
            wav_bytes=None,
            reason=parse_reason,
            verified_free=True,
            http_status=200,
        )
    return GeminiHttpResult(
        ok=True,
        wav_bytes=wav_bytes,
        reason="ok",
        verified_free=True,
        http_status=200,
    )
