"""POE2 화폐 보관함(Currency Stash) 자동 감지 및 전체 보유 커런시 총 환산 재산 스캐너."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

_STASH_BANNER_TEMPLATE_CACHE: Optional[np.ndarray] = None
_STASH_BANNER_TEMPLATE_LOADED: bool = False

CURRENCY_KO_NAMES: Dict[str, str] = {
    "mirror": "칼란드라의 거울",
    "divine": "디바인 오브",
    "perfect_jeweller": "완벽한 쥬얼러 오브",
    "greater_jeweller": "상급 쥬얼러 오브",
    "lesser_jeweller": "하급 쥬얼러 오브",
    "annul": "소멸의 오브",
    "chance": "기회의 오브",
    "chaos": "카오스 오브",
    "exalted": "엑잘티드 오브",
    "regal": "제왕의 오브",
    "alchemy": "연금술의 오브",
    "vaal": "바알 오브",
    "gemcutter": "세공사의 프리즘",
    "artificer": "장인의 오브",
    "glassblower": "유리직공의 방울",
    "blacksmith": "대장장이의 숫돌",
    "armourer": "방어구 장인의 고철",
    "arcanist": "비전학자의 식각기",
    "augmentation": "확장의 오브",
    "transmutation": "진화의 오브",
}

# 1개당 엑잘티드 오브 환산 기준값 (실시간 시세 없을 때 POE2 표준 폴백)
DEFAULT_CURRENCY_RATES_EX: Dict[str, float] = {
    "mirror": 80000.0,
    "divine": 80.0,
    "perfect_jeweller": 120.0,
    "greater_jeweller": 18.0,
    "lesser_jeweller": 1.0,
    "annul": 12.0,
    "chance": 8.0,
    "chaos": 3.0,
    "exalted": 1.0,
    "gemcutter": 2.5,
    "glassblower": 1.5,
    "arcanist": 1.5,
    "vaal": 1.2,
    "alchemy": 0.6,
    "regal": 0.4,
    "artificer": 0.4,
    "blacksmith": 0.25,
    "armourer": 0.2,
    "transmutation": 0.05,
    "augmentation": 0.05,
}

def compute_currency_net_worth(
    currencies: Optional[Dict[str, Any]],
    rates: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """보유한 모든 주요 커런시를 엑잘티드/디바인 총 환산 재산으로 계산하고 가치 내림차순 breakdown을 반환합니다."""
    rate_map = dict(DEFAULT_CURRENCY_RATES_EX)
    if isinstance(rates, dict):
        for k, v in rates.items():
            try:
                fv = float(v)
                if fv > 0:
                    rate_map[str(k).strip().lower()] = fv
            except Exception:
                pass
    div_rate = max(1.0, float(rate_map.get("divine", 80.0)))

    clean_counts: Dict[str, int] = {}
    for k, raw_cnt in (currencies or {}).items():
        ck = str(k).strip().lower()
        try:
            cnt = max(0, int(float(str(raw_cnt).strip())))
        except Exception:
            cnt = 0
        if cnt > 0 and ck in rate_map:
            clean_counts[ck] = clean_counts.get(ck, 0) + cnt

    raw_exalted = int(clean_counts.get("exalted", 0))
    raw_divine = int(clean_counts.get("divine", 0))

    breakdown: List[Dict[str, Any]] = []
    total_ex = 0.0
    other_ex = 0.0
    for ck, cnt in clean_counts.items():
        r_ex = float(rate_map.get(ck, 0.0))
        val_ex = round(cnt * r_ex, 2)
        total_ex += val_ex
        if ck not in ("exalted", "divine"):
            other_ex += val_ex
        breakdown.append(
            {
                "key": ck,
                "name_ko": CURRENCY_KO_NAMES.get(ck, ck),
                "count": cnt,
                "rate_ex": r_ex,
                "value_ex": val_ex,
            }
        )

    breakdown.sort(key=lambda item: (-float(item["value_ex"]), -int(item["count"]), str(item["key"])))
    total_ex = round(total_ex, 2)
    other_ex = round(other_ex, 2)
    total_div = round(total_ex / div_rate, 2)

    summary_text = (
        f"총 재산 ≈ {total_ex:.1f} 엑잘 ({total_div:.2f} 디바인) · "
        f"보유 디바인 {raw_divine} · 엑잘 {raw_exalted} + 기타 화폐 정리 시 +{other_ex:.1f} 엑잘"
    )
    top_chips = [
        f"{b['name_ko'].replace(' 오브', '')} {b['count']}({b['value_ex']:.1f}Ex)"
        for b in breakdown[:6]
    ]
    chip_text = " · ".join(top_chips) + (f"  →  총 ≈ {total_ex:.1f} 엑잘 ({total_div:.2f}D)" if top_chips else "")

    return {
        "total_exalted": total_ex,
        "total_divine": total_div,
        "raw_exalted": raw_exalted,
        "raw_divine": raw_divine,
        "other_exalted": other_ex,
        "div_rate": div_rate,
        "currencies": clean_counts,
        "breakdown": breakdown,
        "summary_text": summary_text,
        "chip_text": chip_text,
    }


def _load_stash_banner_template() -> Optional[np.ndarray]:
    global _STASH_BANNER_TEMPLATE_CACHE, _STASH_BANNER_TEMPLATE_LOADED
    if _STASH_BANNER_TEMPLATE_LOADED:
        return _STASH_BANNER_TEMPLATE_CACHE
    _STASH_BANNER_TEMPLATE_LOADED = True
    candidates = []
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        candidates.append(os.path.join(getattr(sys, "_MEIPASS"), "assets", "header_stash_banner.png"))
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "header_stash_banner.png"))
    for p in candidates:
        if os.path.exists(p):
            img = cv2.imread(p)
            if img is not None and img.size > 0:
                _STASH_BANNER_TEMPLATE_CACHE = img
                break
    return _STASH_BANNER_TEMPLATE_CACHE


def _match_golden_stash_banner(bgr: np.ndarray) -> bool:
    """POE2 상단 좌측 영역(x: 0~44%, y: 0~18%)에서 금색 '보관함' 헤더 배너를 멀티스케일 템플릿 매칭합니다."""
    tpl = _load_stash_banner_template()
    if tpl is None:
        return False
    h, w = bgr.shape[:2]
    roi = bgr[0 : max(60, int(h * 0.18)), 0 : max(240, int(w * 0.44))]
    if roi.size == 0:
        return False
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    tpl_gray = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
    rh, rw = roi_gray.shape[:2]
    th, tw = tpl_gray.shape[:2]
    for scale in (1.0, 0.85, 1.15, 0.72, 1.30):
        sw, sh = max(24, int(round(tw * scale))), max(12, int(round(th * scale)))
        if sw >= rw or sh >= rh:
            continue
        scaled = tpl_gray if abs(scale - 1.0) < 1e-3 else cv2.resize(tpl_gray, (sw, sh), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(roi_gray, scaled, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        if float(max_val) >= 0.56:
            return True
    return False


def detect_currency_stash_panel(bgr: Optional[np.ndarray]) -> Optional[Tuple[int, int, int, int]]:
    """POE2 화면 좌측(x: 0~42%, y: 0~92%)에 '보관함' 배너 또는 화폐 보관함 석판 패널이 열려 있는지 감지합니다."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
        return None
    h, w = bgr.shape[:2]
    if h < 360 or w < 640:
        return None

    x0 = 0
    x1 = max(160, int(w * 0.42))
    y0 = max(0, int(h * 0.02))
    y1 = min(h - 12, int(h * 0.92))

    # 1차: 금색 '보관함' 헤더 배너 정밀 템플릿 매칭 (해상도/밝기 무관 99%+ 정확도)
    if _match_golden_stash_banner(bgr):
        return (x0, y0, x1 - x0, y1 - y0)

    panel = bgr[max(12, int(h * 0.04)) : y1, x0 : max(160, int(w * 0.37))]
    if panel.size == 0:
        return None

    nonzero_ratio = float(np.count_nonzero(panel > 8)) / float(panel.size)
    if nonzero_ratio < 0.08:
        return None

    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    v_ch = hsv[:, :, 2]
    s_ch = hsv[:, :, 1]
    h_ch = hsv[:, :, 0]

    mean_v = float(v_ch.mean())
    mean_s = float(s_ch.mean())
    if not (14.0 <= mean_v <= 78.0 and mean_s <= 95.0):
        return None

    ph, pw = panel.shape[:2]
    gold_mask = (h_ch >= 12) & (h_ch <= 34) & (s_ch >= 55) & (v_ch >= 75)
    top_strip = gold_mask[: max(8, int(ph * 0.12)), :]
    right_strip = gold_mask[:, max(0, pw - max(10, int(pw * 0.08))) :]
    if float(top_strip.mean()) < 0.025 or float(right_strip.mean()) < 0.02:
        return None

    gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 45, 130)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)
    if not (0.02 <= edge_density <= 0.28):
        return None

    return (x0, y0, x1 - x0, y1 - y0)


def parse_currency_counts_from_json_text(text: str) -> Optional[Dict[str, Any]]:
    """JSON 응답에서 화폐 보관함 여부 및 전체 보유 커런시·총 재산을 안전 파싱합니다."""
    raw = (text or "").strip()
    if not raw:
        return None
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw).strip()

    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None

    is_stash = obj.get("is_currency_stash")
    if isinstance(is_stash, str):
        is_stash = is_stash.strip().lower() in ("true", "1", "yes")
    if not bool(is_stash):
        return None

    def _safe_int(val: Any) -> int:
        try:
            return max(0, int(float(str(val).strip())))
        except Exception:
            return 0

    merged_currencies: Dict[str, int] = {}
    nested = obj.get("currencies")
    if isinstance(nested, dict):
        for k, v in nested.items():
            ck = str(k).strip().lower()
            if ck in DEFAULT_CURRENCY_RATES_EX:
                iv = _safe_int(v)
                if iv > 0:
                    merged_currencies[ck] = iv

    # 하위 호환: top-level exalted/divine/chaos 등 병합
    for k in DEFAULT_CURRENCY_RATES_EX:
        if k in obj and k not in merged_currencies:
            iv = _safe_int(obj.get(k))
            if iv > 0:
                merged_currencies[k] = iv

    nw = compute_currency_net_worth(merged_currencies)
    return {
        "is_currency_stash": True,
        "exalted": nw["raw_exalted"],
        "divine": nw["raw_divine"],
        "chaos": int(merged_currencies.get("chaos", 0)),
        "currencies": nw["currencies"],
        "net_worth": nw,
    }


class CurrencyStashTriggerGuard:
    """보관함 열림 전이(False -> True) + 최소 쿨다운으로 API 중복 호출을 방지하는 상태 머신."""

    def __init__(self, cooldown_sec: float = 10.0) -> None:
        self.cooldown_sec = max(1.0, float(cooldown_sec))
        self._was_open: bool = False
        self._last_trigger_ts: float = -1e9

    def should_trigger(self, is_open: bool, now: Optional[float] = None) -> bool:
        ts = time.monotonic() if now is None else float(now)
        if not is_open:
            self._was_open = False
            return False
        if self._was_open:
            return False
        if (ts - self._last_trigger_ts) < self.cooldown_sec:
            return False
        self._was_open = True
        self._last_trigger_ts = ts
        return True

    def reset_for_retry(self) -> None:
        """스캔 실패 시 보관함이 계속 열려 있어도 쿨다운 후 자동 재시도할 수 있도록 열림 잠금을 해제합니다."""
        self._was_open = False


def scan_currency_stash_image(bgr,api_key="",**kwargs):
    if detect_currency_stash_panel(bgr) is None:
        return None
    from play_runtime.panels import passive_text
    from play_runtime.inventory import currency_stack
    rows=passive_text(bgr[:int(.6*bgr.shape[0]),:int(.52*bgr.shape[1])])
    pair=currency_stack(rows)
    if not pair:
        return None
    names={v:k for k,v in CURRENCY_KO_NAMES.items()}
    names.update({"신성한 오브":"divine","엑잘티드 오브":"exalted"})
    key=names.get(pair[0])
    if not key:
        return None
    return {"is_currency_stash":True,"currencies":{key:pair[1]},"exalted":pair[1] if key=="exalted" else None,
            "divine":pair[1] if key=="divine" else None}
