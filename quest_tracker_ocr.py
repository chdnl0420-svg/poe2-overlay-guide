"""POE2 우측 퀘스트 추적창 실시간 읽기(Gemini Vision) 및 변경 감지 모듈."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
import time
import urllib.request
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

GEMINI_FLASH_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.5-flash:generateContent"
)
VERTEX_FLASH_ENDPOINT = (
    "https://aiplatform.googleapis.com/v1/publishers/google/models/"
    "gemini-2.5-flash:generateContent"
)


def build_gemini_quest_endpoint(api_key: str) -> str:
    """Vertex AI Express(AQ.) 키와 Google AI Studio(AIza) 키에 맞는 Gemini 2.5 Flash 엔드포인트를 반환합니다."""
    clean_key = str(api_key or "").strip()
    base = VERTEX_FLASH_ENDPOINT if clean_key.startswith("AQ.") else GEMINI_FLASH_ENDPOINT
    return f"{base}?key={clean_key}"

_QUEST_OCR_PROMPT = (
    "이 이미지는 패스 오브 엑자일 2(Path of Exile 2) 게임 화면의 우측 퀘스트 추적창입니다.\n"
    "화면에 표시된 진행 중인 퀘스트 목록을 위에서 아래 순서대로 JSON 배열로 추출하세요.\n"
    "형식: [{\"title\": \"퀘스트 제목\", \"objective\": \"현재 목표 문구\"}]\n"
    "- 각 항목의 title은 황금색/밝은 제목(예: 수수께끼의 그늘, 소집), objective는 그 아래 목표(예: 그렐우드에 있는 으스스한 덩굴 입구 찾기)입니다.\n"
    "- 퀘스트 추적창 텍스트가 보이지 않거나 읽을 퀘스트가 없으면 빈 배열 []만 반환하세요.\n"
    "- 반드시 순수 JSON 배열만 출력하세요."
)


def crop_quest_tracker_region(bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """POE2 전체 화면에서 우측 퀘스트 추적창 영역(x: 66~100%, y: 18~66%)을 크롭합니다."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None
    h, w = bgr.shape[:2]
    if w < 100 or h < 100:
        return None
    x0 = int(w * 0.66)
    y0 = int(h * 0.18)
    y1 = max(y0 + 32, int(h * 0.66))
    crop = bgr[y0:y1, x0:w]
    return crop if crop.size > 0 else None


def quest_tracker_signature(crop_bgr: Optional[np.ndarray]) -> str:
    """우측 퀘스트 추적창 텍스트 영역의 노이즈 내성 소형 시그니처 해시를 반환합니다."""
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return ""
    h, w = crop_bgr.shape[:2]
    # 우측 정렬 퀘스트 텍스트가 모이는 영역(x: 20~98%, y: 5~95%) 집중 샘플링
    roi = crop_bgr[
        int(h * 0.05) : max(int(h * 0.05) + 1, int(h * 0.95)),
        int(w * 0.20) : max(int(w * 0.20) + 1, int(w * 0.98)),
    ]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    small = cv2.resize(gray, (48, 24), interpolation=cv2.INTER_AREA)
    # 배경 대비 밝은 퀘스트 글자만 이진화(median + 30)해 미세 밝기/안개 노이즈는 동일 해시 유지
    thresh = float(np.median(small)) + 30.0
    bits = (small.astype(np.float32) >= thresh).astype(np.uint8)
    return hashlib.sha1(bits.tobytes()).hexdigest()[:16]


def _default_http_post(url: str, payload: bytes, timeout: float) -> bytes:
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def extract_active_quests(
    crop_bgr: Optional[np.ndarray],
    gemini_api_key: str,
    timeout: float = 12.0,
    http_post: Optional[Callable[[str, bytes, float], bytes]] = None,
) -> List[Dict[str, str]]:
    """우측 퀘스트 추적창 이미지에서 진행 중인 퀘스트 목록([{'title', 'objective'}])을 추출합니다."""
    api_key = str(gemini_api_key or "").strip()
    if not api_key or crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return []

    h, w = crop_bgr.shape[:2]
    send_img = crop_bgr
    if w > 768:
        sc = 768.0 / float(w)
        send_img = cv2.resize(crop_bgr, (768, max(32, int(round(h * sc)))), interpolation=cv2.INTER_AREA)

    ok, enc = cv2.imencode(".jpg", send_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return []
    b64_img = base64.b64encode(enc.tobytes()).decode("ascii")

    body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": _QUEST_OCR_PROMPT},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }
    url = build_gemini_quest_endpoint(api_key)
    poster = http_post or _default_http_post
    try:
        raw_bytes = poster(url, json.dumps(body).encode("utf-8"), timeout)
        data = json.loads(raw_bytes.decode("utf-8"))
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
        if not text:
            return []
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
        parsed = json.loads(cleaned)
        if not isinstance(parsed, list):
            return []
        out: List[Dict[str, str]] = []
        for item in parsed[:4]:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            objective = str(item.get("objective") or "").strip()
            if title or objective:
                out.append({"title": title, "objective": objective})
        return out
    except Exception:
        return []


def format_active_quest_summary(quests: Optional[List[Dict[str, str]]], max_items: int = 6) -> str:
    """활성 퀘스트 전체 목록(최대 6개)을 AI 방향 판단·배너용 요약 문자열로 변환합니다."""
    if not quests:
        return ""
    parts: List[str] = []
    for q in quests[: max(1, int(max_items))]:
        t = str(q.get("title") or "").strip()
        obj = str(q.get("objective") or "").strip()
        if t and obj:
            parts.append(f"{t}: {obj}")
        elif obj or t:
            parts.append(obj or t)
    return " / ".join(parts)


class QuestTrackerWatcher:
    """우측 퀘스트 추적창 변화를 감지해 동일 퀘스트 중복 호출을 막고, 변경 시에만 비동기 추출합니다."""

    def __init__(
        self,
        extractor: Optional[Callable[[np.ndarray, str], List[Dict[str, str]]]] = None,
        max_stale_sec: float = 20.0,
    ) -> None:
        self._extractor = extractor or extract_active_quests
        self._max_stale_sec = max(0.0, float(max_stale_sec))
        self._lock = threading.Lock()
        self._last_sig: Optional[str] = None
        self._last_success_ts: float = 0.0
        self._last_quests: List[Dict[str, str]] = []
        self._busy: bool = False

    def reset(self) -> None:
        with self._lock:
            self._last_sig = None
            self._last_success_ts = 0.0

    def process_frame(
        self,
        bgr: Optional[np.ndarray],
        gemini_api_key: str,
        on_quests_changed: Callable[[List[Dict[str, str]]], None],
        already_cropped: bool = False,
        force: bool = False,
        blocking: bool = False,
    ) -> bool:
        """현재 프레임의 우측 퀘스트 추적창을 확인해 변경되었거나 주기(max_stale_sec) 경과 시 비동기 추출합니다."""
        if not str(gemini_api_key or "").strip() or bgr is None:
            return False

        crop = bgr.copy() if already_cropped else crop_quest_tracker_region(bgr)
        if crop is None:
            return False
        crop = crop.copy()

        sig = quest_tracker_signature(crop)
        if not sig:
            return False

        now = time.monotonic()
        with self._lock:
            if self._busy:
                return False
            is_stale = (
                self._max_stale_sec > 0.0
                and self._last_success_ts > 0.0
                and (now - self._last_success_ts) >= self._max_stale_sec
            )
            if not force and not is_stale and sig == self._last_sig:
                return False
            self._busy = True

        def _worker() -> None:
            try:
                quests = self._extractor(crop, gemini_api_key)
                if not quests:
                    # 실패/빈 응답 시에는 _last_sig를 고정하지 않아 다음 폴링에서 즉시 재시도 허용
                    return
                changed = False
                with self._lock:
                    self._last_sig = sig
                    self._last_success_ts = time.monotonic()
                    if quests != self._last_quests:
                        self._last_quests = quests
                        changed = True
                if changed:
                    on_quests_changed(quests)
            finally:
                with self._lock:
                    self._busy = False

        if blocking:
            _worker()
        else:
            t = threading.Thread(target=_worker, name="quest-tracker-ocr", daemon=True)
            t.start()
        return True
