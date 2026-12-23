"""POE2 우측 퀘스트 추적창 실시간 읽기(Windows OCR) 및 변경 감지 모듈."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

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


def extract_active_quests(crop_bgr,legacy_key="",**kwargs):
    if crop_bgr is None or not crop_bgr.size:
        return []
    from play_runtime.panels import passive_text
    result=[]
    for row in sorted(passive_text(crop_bgr),key=lambda r:r["y"]):
        text=row["text"].strip()
        if not text or any(k in text for k in ("몬스터 레벨","서버","리그")):
            continue
        x,y,w,h=(int(row[k]) for k in ("x","y","w","h"))
        patch=crop_bgr[max(0,y):y+h,max(0,x):x+w]
        if not patch.size:
            continue
        gold=cv2.inRange(cv2.cvtColor(patch,cv2.COLOR_BGR2HSV),(10,55,100),(39,255,255))
        if cv2.countNonZero(gold)>gold.size*.03:
            result.append(dict(title=text,objective=""))
        elif result:
            result[-1]["objective"]=(result[-1]["objective"]+" "+text).strip()
    return result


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
        self._generation: int = 0

    def reset(self) -> None:
        with self._lock:
            self._generation += 1
            self._last_sig = None
            self._last_success_ts = 0.0

    def process_frame(
        self,
        bgr: Optional[np.ndarray],
        legacy_key: str,
        on_quests_changed: Callable[[List[Dict[str, str]]], None],
        already_cropped: bool = False,
        force: bool = False,
        blocking: bool = False,
        on_quests_observed: Optional[Callable[[List[Dict[str, str]], float], None]] = None,
    ) -> bool:
        if bgr is None:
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
            gen = self._generation
        observed_at = time.time()

        def _worker() -> None:
            try:
                quests = self._extractor(crop, legacy_key)
                if not quests:
                    with self._lock:
                        stale = gen != self._generation
                        if not stale:
                            self._last_sig = None
                            self._last_success_ts = 0.0
                    if not stale and on_quests_observed is not None:
                        on_quests_observed([], observed_at)
                    return
                snapshot = [dict(q) if isinstance(q, dict) else q for q in quests]
                changed = False
                stale = False
                with self._lock:
                    if gen != self._generation:
                        stale = True
                    else:
                        self._last_sig = sig
                        self._last_success_ts = time.monotonic()
                        if snapshot != self._last_quests:
                            self._last_quests = list(snapshot)
                            changed = True
                if stale:
                    return
                if changed:
                    on_quests_changed(list(snapshot))
                if on_quests_observed is not None:
                    on_quests_observed(list(snapshot), observed_at)
            finally:
                with self._lock:
                    self._busy = False

        if blocking:
            _worker()
        else:
            t = threading.Thread(target=_worker, name="quest-tracker-ocr", daemon=True)
            t.start()
        return True
