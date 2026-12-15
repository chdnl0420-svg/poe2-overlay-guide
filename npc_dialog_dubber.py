"""POE2 NPC 대화 팝업 자동 감지 및 Gemini Vision 영어→한국어 번역 더빙 연동 모듈."""
from __future__ import annotations

import base64
import difflib
import hashlib
import json
import re
import threading
import time
import urllib.request
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

GEMINI_FLASH_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.5-flash:generateContent"
)

_TRANSLATE_PROMPT = (
    "이 이미지는 패스 오브 엑자일 2(Path of Exile 2) 게임의 NPC 대화 팝업입니다.\n"
    "상단 이름표의 화자 이름(speaker)과 중앙 대화창의 대사(korean_text)를 JSON으로 추출하세요.\n"
    "- 대사가 영어라면 중세 다크 판타지 RPG 한국어 게임 대사 톤으로 자연스럽게 번역하세요.\n"
    "- 대사가 이미 한국어라면 원문 그대로 추출하세요.\n"
    "- 하단의 '계속' 버튼이나 배경 미니맵 글자는 절대 대사에 포함하지 마세요.\n"
    "- NPC 대화 팝업이 아니거나 읽을 대사가 없으면 {\"speaker\": \"\", \"korean_text\": \"\"}를 반환하세요.\n"
    "반드시 순수 JSON 객체만 출력하세요: {\"speaker\": \"...\", \"korean_text\": \"...\"}"
)


def _cluster_indices(indices: np.ndarray, gap: int = 6) -> list[int]:
    """인접한 행/열 인덱스를 하나의 대표 중심 인덱스로 묶습니다."""
    if len(indices) == 0:
        return []
    clusters: list[int] = []
    start = int(indices[0])
    prev = start
    for idx in indices[1:]:
        val = int(idx)
        if val - prev > gap:
            clusters.append((start + prev) // 2)
            start = val
        prev = val
    clusters.append((start + prev) // 2)
    return clusters


def detect_npc_dialog_box(bgr: Optional[np.ndarray]) -> Optional[Tuple[int, int, int, int]]:
    """POE2 중앙 NPC 대화 팝업(상단 화자 이름표 + 어두운 가로 대화창 + 하단 구분선/'계속')을 감지합니다.

    감지 성공 시 화자 이름표까지 포함한 크롭 사각형 (x, y, w, h)을 반환하고,
    패시브 트리·젬 가공·스킬·소셜·일반 화면에서는 None을 반환합니다.
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None
    orig_h, orig_w = bgr.shape[:2]
    # POE2 게임 창과 NPC 대화 팝업은 항상 가로형(w > h)이므로 세로형 단독 창(소셜/스킬)을 사전 배제합니다.
    if orig_w < 300 or orig_h < 180 or orig_w < orig_h:
        return None

    ds = 1.0
    work = bgr
    if orig_w > 768:
        ds = 768.0 / float(orig_w)
        work = cv2.resize(bgr, (768, max(64, int(round(orig_h * ds)))), interpolation=cv2.INTER_AREA)
    h, w = work.shape[:2]

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    # 1) 중앙 가로 대역(36%~64%)에서 강한 수평 테두리(대화창 상단/하단 금속 바) 후보 탐색
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    cx_l = int(w * 0.36)
    cx_r = int(w * 0.64)
    mid_span = max(1, cx_r - cx_l)
    edge_frac = (sobel_y[:, cx_l:cx_r] >= 18.0).sum(axis=1) / float(mid_span)
    raw_bars = np.where(edge_frac >= 0.65)[0]
    bars = _cluster_indices(raw_bars, gap=8)
    if len(bars) < 2:
        return None

    min_bh = max(40, int(h * 0.13))
    max_bh = int(h * 0.65)
    best_cand: Optional[Tuple[float, int, int, int, int]] = None

    for i in range(len(bars)):
        y_top = bars[i]
        for j in range(i + 1, len(bars)):
            y_bot = bars[j]
            bh = y_bot - y_top
            if bh < min_bh or bh > max_bh:
                continue

            # 2) 상·하단 금속 바의 수평 에지 연속 구간으로 정확한 가로 범위(x0..x1) 산출
            # (어두운 배경 위에서도 대화창 바깥으로 번지지 않도록 상·하단 바 에지 기준 확장)
            top_edge = sobel_y[max(0, y_top - 4) : min(h, y_top + 5), :].max(axis=0)
            bot_edge = sobel_y[max(0, y_bot - 4) : min(h, y_bot + 5), :].max(axis=0)
            both_bar = (top_edge >= 14.0) & (bot_edge >= 14.0)
            mid_x = w // 2
            if float(both_bar[max(0, mid_x - 24) : min(w, mid_x + 25)].mean()) < 0.60:
                continue

            x0 = mid_x
            miss = 0
            while x0 > 0:
                if both_bar[x0]:
                    miss = 0
                else:
                    miss += 1
                    if miss >= 10:
                        x0 += miss
                        break
                x0 -= 1
            x1 = mid_x
            miss = 0
            while x1 < w - 1:
                if both_bar[x1]:
                    miss = 0
                else:
                    miss += 1
                    if miss >= 10:
                        x1 -= miss
                        break
                x1 += 1

            bw = x1 - x0
            if bw < int(w * 0.28):
                continue

            # 가로로 긴 직사각형 종횡비 검증 (POE2 NPC 대화창 실측 ~3.5:1)
            aspect = float(bw) / float(bh)
            if not (2.1 <= aspect <= 5.2):
                continue

            # 수평 중앙 정렬 검증
            box_cx = (x0 + x1) * 0.5
            if abs(box_cx / float(w) - 0.5) > 0.14:
                continue

            # 3) 내부 어두운 단색 배경 비율 & 밝기 + 수직 에지 부재(매끄러운 대화창 내부) 검증
            # (G 스킬 창의 원형 소켓·세로 구분선 오탐 100% 차단: NPC 대화창 하단부 mean_sx ~6.5 vs 스킬 창 ~29.3)
            iy0 = y_top + max(6, int(bh * 0.10))
            iy1 = y_bot - max(6, int(bh * 0.10))
            ix0 = x0 + max(4, int(bw * 0.05))
            ix1 = x1 - max(4, int(bw * 0.05))
            if iy1 <= iy0 + 10 or ix1 <= ix0 + 20:
                continue
            inner = gray[iy0:iy1, ix0:ix1]
            dark_ratio = float((inner < 34).mean())
            mean_v = float(inner.mean())
            if dark_ratio < 0.72 or not (6.0 <= mean_v <= 38.0):
                continue

            # 하단부(50%~85%) 수직 에지 밀도 검사 (NPC 대화창은 매끄러운 검은 배경이라 매우 낮음)
            ly0 = y_top + int(bh * 0.50)
            ly1 = y_top + int(bh * 0.85)
            if ly1 > ly0 + 6:
                lower_sx = np.abs(cv2.Sobel(gray[ly0:ly1, ix0:ix1], cv2.CV_32F, 1, 0, ksize=3))
                if float(lower_sx.mean()) > 16.0:
                    continue

            # 4) 필수 고유 시그니처: 하단 '계속' 위 중앙에만 짧게 놓인 얇은 밝은 수평 구분선
            # (중앙 36%는 밝고 양쪽 날개는 어두워야 함 — 스킬 창/소셜 창의 전폭 구분선 오탐 100% 차단!)
            div_y0 = y_top + int(bh * 0.58)
            div_y1 = y_top + int(bh * 0.86)
            div_x0 = max(ix0, int(round(box_cx - bw * 0.18)))
            div_x1 = min(ix1, int(round(box_cx + bw * 0.18)))
            wing_l0 = max(ix0, x0 + int(bw * 0.06))
            wing_l1 = max(wing_l0 + 4, x0 + int(bw * 0.20))
            wing_r0 = min(ix1 - 4, x1 - int(bw * 0.20))
            wing_r1 = min(ix1, x1 - int(bw * 0.06))
            if div_y1 <= div_y0 + 4 or div_x1 <= div_x0 + 16:
                continue

            best_div_y = -1
            best_div_contrast = 0.0
            for dy in range(div_y0, div_y1):
                above_y = max(y_top + 2, dy - 4)
                below_y = min(y_bot - 2, dy + 4)
                row_cur = gray[dy, div_x0:div_x1].astype(np.float32)
                row_ref = 0.5 * (
                    gray[above_y, div_x0:div_x1].astype(np.float32)
                    + gray[below_y, div_x0:div_x1].astype(np.float32)
                )
                diff = row_cur - row_ref
                c_val = float(diff.mean())
                c_frac = float((diff >= 4.0).mean())
                if c_val <= best_div_contrast or c_frac < 0.58:
                    continue
                # 양쪽 날개(좌 6~20%, 우 80~94%)는 구분선이 없어야 함 (중앙 짧은 구분선 확인)
                wl_diff = float(gray[dy, wing_l0:wing_l1].astype(np.float32).mean()) - 0.5 * (
                    float(gray[above_y, wing_l0:wing_l1].astype(np.float32).mean())
                    + float(gray[below_y, wing_l0:wing_l1].astype(np.float32).mean())
                )
                wr_diff = float(gray[dy, wing_r0:wing_r1].astype(np.float32).mean()) - 0.5 * (
                    float(gray[above_y, wing_r0:wing_r1].astype(np.float32).mean())
                    + float(gray[below_y, wing_r0:wing_r1].astype(np.float32).mean())
                )
                if max(wl_diff, wr_diff) < c_val * 0.45:
                    best_div_contrast = c_val
                    best_div_y = dy

            if best_div_y < 0 or best_div_contrast < 6.5:
                continue

            # 5) 상·중단 대화 텍스트 픽셀 존재 확인 (빈 어두운 상자 차단)
            txt_y0 = y_top + max(4, int(bh * 0.08))
            txt_y1 = max(txt_y0 + 8, best_div_y - 4)
            txt_roi = gray[txt_y0:txt_y1, ix0:ix1]
            bright_frac = float((txt_roi >= 105).mean())
            if not (0.003 <= bright_frac <= 0.22):
                continue

            # 6) 구분선 아래 중앙 '계속' 텍스트 존재 확인
            cont_y0 = min(y_bot - 2, best_div_y + 2)
            cont_y1 = max(cont_y0 + 3, y_bot - 3)
            cont_x0 = max(ix0, int(round(box_cx - bw * 0.18)))
            cont_x1 = min(ix1, int(round(box_cx + bw * 0.18)))
            cont_roi = gray[cont_y0:cont_y1, cont_x0:cont_x1]
            if int((cont_roi >= 65).sum()) < 5 or float(cont_roi.mean()) > 48.0:
                continue

            score = best_div_contrast * dark_ratio * (1.0 - abs(aspect - 3.55) / 5.0)
            if best_cand is None or score > best_cand[0]:
                best_cand = (score, x0, y_top, bw, bh)

    if best_cand is None:
        return None

    _, bx, by, bw, bh = best_cand
    # 상단 화자 이름표('바릭' 등)까지 포함하도록 위쪽 42% 확장
    crop_x = max(0, bx - int(bw * 0.03))
    crop_y = max(0, by - int(bh * 0.42))
    crop_r = min(w, bx + bw + int(bw * 0.03))
    crop_b = min(h, by + bh + int(bh * 0.08))

    inv_ds = 1.0 / ds
    rx = int(round(crop_x * inv_ds))
    ry = int(round(crop_y * inv_ds))
    rw = min(orig_w - rx, int(round((crop_r - crop_x) * inv_ds)))
    rh = min(orig_h - ry, int(round((crop_b - crop_y) * inv_ds)))
    if rw < 120 or rh < 60:
        return None
    return (rx, ry, rw, rh)


def _dialog_text_patch(crop_bgr: Optional[np.ndarray]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """대화창 대사 영역의 48x18 그레이스케일 + 이진 비트맵 패치를 반환합니다."""
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return None
    h, w = crop_bgr.shape[:2]
    # 화자 이름표 + 본문 대사 영역 집중 크롭
    roi = crop_bgr[
        int(h * 0.12) : max(int(h * 0.12) + 1, int(h * 0.82)),
        int(w * 0.08) : max(int(w * 0.08) + 1, int(w * 0.92)),
    ]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    small = cv2.resize(gray, (48, 18), interpolation=cv2.INTER_AREA)
    # 어두운 배경 대비 밝은 대사 픽셀만 이진화(median + 28)해 ±1~5 밝기 노이즈에도 동일 해시 유지
    thresh = float(np.median(small)) + 28.0
    bits = (small.astype(np.float32) >= thresh).astype(np.uint8)
    return small, bits


def dialog_patches_similar(
    patch_a: Optional[Tuple[np.ndarray, np.ndarray]],
    patch_b: Optional[Tuple[np.ndarray, np.ndarray]],
) -> bool:
    """두 대화창 패치가 배경·커서 미세 변동 수준의 동일 대화창인지 판별합니다."""
    if patch_a is None or patch_b is None:
        return False
    small_a, bits_a = patch_a
    small_b, bits_b = patch_b
    if small_a.shape != small_b.shape or bits_a.shape != bits_b.shape:
        return False
    bit_diff = float((bits_a != bits_b).mean())
    gray_mad = float(np.abs(small_a.astype(np.float32) - small_b.astype(np.float32)).mean())
    return bit_diff <= 0.045 and gray_mad <= 6.5


def dialog_signature(crop_bgr: Optional[np.ndarray]) -> str:
    """대화창 대사 영역의 노이즈 내성 소형 시그니처 해시를 반환합니다(동일 대사 중복 번역 차단)."""
    patch = _dialog_text_patch(crop_bgr)
    if patch is None:
        return ""
    _, bits = patch
    return hashlib.sha1(bits.tobytes()).hexdigest()[:16]


def _normalize_dialog_text(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", (text or "").lower())


def _dialog_texts_similar(norm_a: str, norm_b: str) -> bool:
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    if min(len(norm_a), len(norm_b)) < 10:
        return False
    if len(norm_a) >= 20 and len(norm_b) >= 20 and norm_a[:20] == norm_b[:20]:
        return True
    return difflib.SequenceMatcher(None, norm_a, norm_b).ratio() >= 0.78


def _default_http_post(url: str, payload: bytes, timeout: float) -> bytes:
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def extract_and_translate_dialog(
    crop_bgr: Optional[np.ndarray],
    gemini_api_key: str,
    timeout: float = 12.0,
    http_post: Optional[Callable[[str, bytes, float], bytes]] = None,
) -> Optional[Tuple[str, str]]:
    """크롭된 NPC 대화창 이미지를 Gemini 2.5 Flash로 읽어 (화자, 한국어 대사) 튜플을 반환합니다."""
    api_key = str(gemini_api_key or "").strip()
    if not api_key or crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return None

    h, w = crop_bgr.shape[:2]
    send_img = crop_bgr
    if w > 900:
        sc = 900.0 / float(w)
        send_img = cv2.resize(crop_bgr, (900, max(32, int(round(h * sc)))), interpolation=cv2.INTER_AREA)

    ok, enc = cv2.imencode(".jpg", send_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return None
    b64_img = base64.b64encode(enc.tobytes()).decode("ascii")

    body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": _TRANSLATE_PROMPT},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    endpoint = (
        "https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-flash:generateContent"
        if api_key.startswith("AQ.")
        else GEMINI_FLASH_ENDPOINT
    )
    url = f"{endpoint}?key={api_key}"
    poster = http_post or _default_http_post
    try:
        raw_bytes = poster(url, json.dumps(body).encode("utf-8"), timeout)
        data = json.loads(raw_bytes.decode("utf-8"))
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
        if not text:
            return None
        # 혹시 코드 펜스가 감싸고 있으면 제거
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
        parsed = json.loads(cleaned)
        speaker = str(parsed.get("speaker", "")).strip()
        korean_text = str(parsed.get("korean_text", "")).strip()
        if not korean_text:
            return None
        return (speaker or "NPC", korean_text)
    except Exception:
        return None


class NpcDialogWatcher:
    """NPC 대화 팝업을 감지해 동일 대사 중복을 차단하고, 새 대사만 비동기 번역·콜백 전달합니다."""

    def __init__(
        self,
        translator: Optional[Callable[[np.ndarray, str], Optional[Tuple[str, str]]]] = None,
        text_dedup_ttl_sec: float = 30.0,
    ) -> None:
        self._translator = translator or extract_and_translate_dialog
        self._text_dedup_ttl_sec = max(0.0, float(text_dedup_ttl_sec))
        self._lock = threading.Lock()
        self._last_sig: Optional[str] = None
        self._last_patch: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._recent_texts: List[Tuple[float, str, str]] = []
        self._busy: bool = False

    def reset(self) -> None:
        with self._lock:
            self._last_sig = None
            self._last_patch = None
            self._recent_texts.clear()

    def _is_recent_text_locked(self, now: float, speaker: str, korean_text: str) -> bool:
        if self._text_dedup_ttl_sec <= 0.0:
            return False
        self._recent_texts = [
            entry for entry in self._recent_texts if (now - entry[0]) <= self._text_dedup_ttl_sec
        ]
        norm_spk = _normalize_dialog_text(speaker)
        norm_txt = _normalize_dialog_text(korean_text)
        if not norm_txt:
            return True
        for _, prev_spk, prev_txt in self._recent_texts:
            if _dialog_texts_similar(norm_txt, prev_txt) and (
                not norm_spk or not prev_spk or norm_spk == prev_spk
            ):
                return True
        self._recent_texts.append((now, norm_spk, norm_txt))
        return False

    def process_frame(
        self,
        bgr: Optional[np.ndarray],
        gemini_api_key: str,
        on_dialogue_ready: Callable[[str, str], None],
        blocking: bool = False,
    ) -> bool:
        """현재 프레임에서 NPC 대화창을 확인하고, 새 대사일 때만 비동기 번역 후 콜백을 호출합니다."""
        if not str(gemini_api_key or "").strip():
            return False

        rect = detect_npc_dialog_box(bgr)
        if rect is None:
            with self._lock:
                self._last_sig = None
                self._last_patch = None
            return False

        x, y, w, h = rect
        crop = bgr[y : y + h, x : x + w].copy()
        patch = _dialog_text_patch(crop)
        if patch is None:
            return False
        sig = hashlib.sha1(patch[1].tobytes()).hexdigest()[:16]

        with self._lock:
            if (
                self._busy
                or sig == self._last_sig
                or dialog_patches_similar(self._last_patch, patch)
            ):
                return False
            self._busy = True
            self._last_sig = sig
            self._last_patch = patch

        def _worker() -> None:
            try:
                res = self._translator(crop, gemini_api_key)
                if res is not None:
                    speaker, korean_text = res
                    if korean_text:
                        now = time.monotonic()
                        with self._lock:
                            if self._is_recent_text_locked(now, speaker, korean_text):
                                return
                        on_dialogue_ready(speaker, korean_text)
            finally:
                with self._lock:
                    self._busy = False

        if blocking:
            _worker()
        else:
            t = threading.Thread(target=_worker, name="npc-dialog-dubber", daemon=True)
            t.start()
        return True
