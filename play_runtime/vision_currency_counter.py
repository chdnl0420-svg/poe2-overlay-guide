"""Real-time currency counter & currency_per_hour tracker feeding 0th/3rd/4th/5th RL rewards."""
from __future__ import annotations

import re
import time
from threading import Lock
from typing import Any, Dict, Optional, Tuple

# Approximate Exalted Orb equivalent weights for common POE2 currency drops/trades
_CURRENCY_WEIGHTS: Tuple[Tuple[re.Pattern, float], ...] = (
    (re.compile(r"신성한\s*오브|divine\s*orb", re.I), 100.0),
    (re.compile(r"엑잘티드\s*오브|exalted\s*orb", re.I), 1.0),
    (re.compile(r"카오스\s*오브|chaos\s*orb", re.I), 2.5),
    (re.compile(r"바알\s*오브|vaal\s*orb", re.I), 0.5),
    (re.compile(r"제왕의\s*오브|regal\s*orb", re.I), 0.25),
    (re.compile(r"연금술의\s*오브|orb\s*of\s*alchemy", re.I), 0.4),
    (re.compile(r"확장의\s*오브|진화의\s*오브|orb\s*of\s*(?:transmutation|augmentation)", re.I), 0.05),
)
_ACQUIRE_RE = re.compile(r"(?:획득|받았|거래|완료|수령|received|acquired|trade\s+accepted|looted)", re.I)
# PoE2 KakaoClient.txt 플레이어 채팅 프리픽스($거래, #전체, &길드, %파티, @귓속말, <길드태그>, From/To)
_CHAT_LINE_RE = re.compile(r"\]\s*(?:[\$#&%@<]|From\s|To\s)", re.I)
# RMT 현금거래 스팸 문구("디바인 [ 90 원 ]", 카톡/계좌/URL 홍보 등) 원천 차단
_RMT_SPAM_RE = re.compile(
    r"(?:\[\s*\d+\s*원\s*\]|\b\d+\s*원\b|카톡|카카오톡|텔레그램|오픈채팅|현금거래|무통장|계좌|http[s]?://|\.com\b|\.kr\b)",
    re.I,
)


def parse_currency_exalt_from_log_line(line: str) -> float:
    """Parse verified acquisition/trade currency value in Exalted Orb equivalents from a client log line."""
    if not isinstance(line, str) or not line.strip():
        return 0.0
    if _CHAT_LINE_RE.search(line) or _RMT_SPAM_RE.search(line):
        return 0.0
    if not _ACQUIRE_RE.search(line):
        return 0.0
    for pattern, weight in _CURRENCY_WEIGHTS:
        if pattern.search(line):
            m_qty = re.search(r"(?:x|×|\*)\s*(\d{1,3})\b|\b(\d{1,3})\s*개", line, re.I)
            qty = int(m_qty.group(1) or m_qty.group(2)) if m_qty else 1
            qty = max(1, min(100, qty))
            return round(weight * qty, 4)
    return 0.0


def estimate_inventory_currency_gold_density(frame: Any) -> Optional[float]:
    """Estimate warm gold/amber/cyan currency icon pixel density inside the 12x5 inventory grid (960x576)."""
    if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 3:
        return None
    h, w = int(frame.shape[0]), int(frame.shape[1])
    if h < 120 or w < 160:
        return None
    # Standard 12x5 inventory region (safe non-equipped bottom-right grid)
    roi = frame[int(h * 0.57) : int(h * 0.84), int(w * 0.675) : int(w * 0.985)]
    if roi.size == 0:
        return None
    b = roi[:, :, 0].astype("int16")
    g = roi[:, :, 1].astype("int16")
    r = roi[:, :, 2].astype("int16")
    # Gold/amber currency orbs (Exalted/Divine/Regal/Chaos) or bright cyan currency shards
    gold_mask = (r >= 130) & (g >= 95) & ((r - b) >= 40)
    cyan_mask = (b >= 145) & (g >= 135) & ((b - r) >= 35)
    density = float((gold_mask | cyan_mask).mean())
    return round(density, 6)


class CurrencyCounter:
    """Tracks net Exalted-equivalent currency gained and real-time currency_per_hour."""

    def __init__(self, *, start_mono: Optional[float] = None) -> None:
        self._lock = Lock()
        self._start_mono = float(start_mono) if start_mono is not None else time.monotonic()
        self._gained_exalt_eq: float = 0.0
        self._events: int = 0
        self._source: str = "none"
        self._baseline_density: Optional[float] = None
        self._last_reported_gained: float = 0.0
        self._last_reported_cph: float = 0.0

    def observe_log_line(self, line: str) -> float:
        val = parse_currency_exalt_from_log_line(line)
        if val <= 0.0:
            return 0.0
        with self._lock:
            self._gained_exalt_eq = round(self._gained_exalt_eq + val, 4)
            self._events += 1
            self._source = "client_log"
            return val

    def observe_inventory_frame(self, frame: Any, *, inventory_open: bool) -> float:
        """Detect net positive currency icon density increase in an open 12x5 inventory."""
        if not inventory_open:
            return 0.0
        density = estimate_inventory_currency_gold_density(frame)
        if density is None:
            return 0.0
        with self._lock:
            if self._baseline_density is None:
                self._baseline_density = density
                return 0.0
            delta = density - self._baseline_density
            if delta >= 0.015:
                # Conservative estimate: +0.015 grid gold-density increase ~= +0.5 Exalted equivalent
                est_gain = round(min(5.0, (delta / 0.015) * 0.5), 4)
                self._gained_exalt_eq = round(self._gained_exalt_eq + est_gain, 4)
                self._baseline_density = density
                self._events += 1
                self._source = "inventory_vision" if self._source == "none" else "log+inventory"
                return est_gain
            if density < self._baseline_density:
                self._baseline_density = density
            return 0.0

    def record_direct_gain(self, exalt_eq: float, *, source: str = "verified") -> None:
        val = float(exalt_eq)
        if val <= 0.0:
            return
        with self._lock:
            self._gained_exalt_eq = round(self._gained_exalt_eq + val, 4)
            self._events += 1
            self._source = source

    def currency_per_hour(self, *, now_mono: Optional[float] = None) -> float:
        now = float(now_mono) if now_mono is not None else time.monotonic()
        with self._lock:
            elapsed = max(10.0, now - self._start_mono)
            return round((self._gained_exalt_eq / elapsed) * 3600.0, 3)

    def consume_reward_deltas(self, *, now_mono: Optional[float] = None) -> Tuple[float, float]:
        """Return (gained_delta_exalt, cph_delta_norm) since last check for 0th/3rd/4th/5th RL rewards."""
        now = float(now_mono) if now_mono is not None else time.monotonic()
        with self._lock:
            elapsed = max(10.0, now - self._start_mono)
            cph = (self._gained_exalt_eq / elapsed) * 3600.0
            gained_delta = max(0.0, round(self._gained_exalt_eq - self._last_reported_gained, 4))
            cph_delta_norm = max(0.0, min(1.0, (cph - self._last_reported_cph) / 100.0))
            self._last_reported_gained = self._gained_exalt_eq
            self._last_reported_cph = cph
            return gained_delta, round(cph_delta_norm, 6)

    def snapshot(self, *, now_mono: Optional[float] = None) -> Dict[str, Any]:
        now = float(now_mono) if now_mono is not None else time.monotonic()
        with self._lock:
            elapsed = max(0.0, now - self._start_mono)
            eff_elapsed = max(10.0, elapsed)
            cph = round((self._gained_exalt_eq / eff_elapsed) * 3600.0, 3)
            return {
                "gained_exalt_eq": round(self._gained_exalt_eq, 4),
                "currency_per_hour": cph,
                "elapsed_sec": round(elapsed, 1),
                "events": self._events,
                "source": self._source,
            }
