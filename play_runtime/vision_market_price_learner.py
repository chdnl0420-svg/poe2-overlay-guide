"""In-game '/' Trade Market option-based price discovery & self-learning memory (MarketPriceLearner)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple

CURRENCY_TO_EXALT: Dict[str, float] = {
    "divine": 100.0,
    "신성한": 100.0,
    "chaos": 2.5,
    "카오스": 2.5,
    "exalt": 1.0,
    "exalted": 1.0,
    "엑잘": 1.0,
    "엑잘티드": 1.0,
    "vaal": 0.5,
    "바알": 0.5,
    "alchemy": 0.4,
    "연금술": 0.4,
    "regal": 0.25,
    "제왕": 0.25,
}

# Core PoE2 affix extractors (Korean + English)
_MOD_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("life", re.compile(r"(?:최대\s*생명력|maximum\s+life)[^\d+-]*[+-]?(\d+)|[+-]?(\d+)\s*(?:최대\s*생명력|to\s+maximum\s+life)", re.I)),
    ("res", re.compile(r"(?:화염|냉기|번개|카오스|모든\s*원소)\s*저항[^\d+-]*[+-]?(\d+)%?|[+-]?(\d+)%?\s*to\s*(?:fire|cold|lightning|chaos|all\s+elemental)\s+resistance", re.I)),
    ("movespeed", re.compile(r"(?:이동\s*속도|movement\s+speed)[^\d+-]*(\d+)%?|(\d+)%?\s*increased\s+movement\s+speed", re.I)),
    ("atk_speed", re.compile(r"(?:공격\s*속도|attack\s+speed)[^\d+-]*(\d+)%?|(\d+)%?\s*increased\s+attack\s+speed", re.I)),
    ("phys_dmg", re.compile(r"(?:물리\s*피해|physical\s+damage)[^\d+-]*(\d+)%?|(\d+)%?\s*increased\s+physical\s+damage", re.I)),
    ("ele_dmg", re.compile(r"(?:원소\s*피해|화염\s*피해|냉기\s*피해|번개\s*피해|elemental\s+damage)[^\d+-]*(\d+)%?|(\d+)%?\s*increased\s+elemental\s+damage", re.I)),
    ("crit", re.compile(r"(?:치명타\s*(?:확률|피해)|critical\s+(?:hit\s+chance|damage))[^\d+-]*(\d+)%?|(\d+)%?\s*increased\s+critical", re.I)),
    ("spirit", re.compile(r"(?:정신력|spirit)[^\d+-]*[+-]?(\d+)|[+-]?(\d+)\s*to\s*spirit", re.I)),
)


def _bucket_value(key: str, val: float) -> str:
    if key == "life":
        return "T1" if val >= 90 else ("T2" if val >= 55 else "T3")
    if key == "res":
        return "T1" if val >= 35 else ("T2" if val >= 20 else "T3")
    if key == "movespeed":
        return "T1" if val >= 30 else ("T2" if val >= 20 else "T3")
    if key in ("atk_speed", "crit"):
        return "T1" if val >= 20 else ("T2" if val >= 10 else "T3")
    if key in ("phys_dmg", "ele_dmg"):
        return "T1" if val >= 100 else ("T2" if val >= 50 else "T3")
    return "T1" if val >= 40 else "T2"


@dataclass(frozen=True)
class ParsedPoe2Item:
    rarity: str  # "unique" | "rare" | "magic" | "normal" | "currency" | "unknown"
    name: str
    base_type: str
    item_level: int
    mods: Dict[str, float]
    item_signature: str
    search_query: str


def parse_poe2_item_clipboard(text: str) -> ParsedPoe2Item:
    """Parse Ctrl+C Korean/English PoE2 item clipboard text into structured signature & '/' market query."""
    raw = str(text or "").strip()
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("---")]

    rarity = "unknown"
    name = ""
    base_type = ""
    item_level = 0

    non_meta: List[str] = []
    for ln in lines:
        low = ln.lower()
        if ln.startswith("아이템 희귀도:") or low.startswith("rarity:"):
            rval = ln.split(":", 1)[1].strip().lower()
            if "고유" in rval or "unique" in rval:
                rarity = "unique"
            elif "희귀" in rval or "rare" in rval:
                rarity = "rare"
            elif "마법" in rval or "magic" in rval:
                rarity = "magic"
            elif "화폐" in rval or "currency" in rval:
                rarity = "currency"
            elif "일반" in rval or "normal" in rval:
                rarity = "normal"
            continue
        if ln.startswith("아이템 레벨:") or low.startswith("item level:"):
            m_ilvl = re.search(r"(\d+)", ln)
            if m_ilvl:
                item_level = int(m_ilvl.group(1))
            continue
        if ln.startswith("아이템 종류:") or low.startswith("item class:"):
            continue
        non_meta.append(ln)

    if non_meta:
        name = non_meta[0]
        base_type = non_meta[1] if len(non_meta) >= 2 and rarity in ("unique", "rare") else non_meta[0]

    mods: Dict[str, float] = {}
    for mod_key, pat in _MOD_PATTERNS:
        total = 0.0
        for ln in lines:
            m = pat.search(ln)
            if m:
                num_str = m.group(1) or (m.group(2) if m.lastindex and m.lastindex >= 2 else None)
                if num_str:
                    total += float(num_str)
        if total > 0.0:
            mods[mod_key] = round(total, 2)

    # Signature: uniques use exact name; rares/magic use base_type + sorted tiered mod buckets
    if rarity == "unique" and name:
        sig = f"unique:{name}"
        query = name
    else:
        buckets = [f"{k}_{_bucket_value(k, v)}" for k, v in sorted(mods.items())]
        base_key = base_type or name or "item"
        sig = f"{rarity}:{base_key}:" + ("+".join(buckets) if buckets else "plain")
        # Build clean '/' market search query (base + top 2 mods)
        top_mods = [k for k, _ in sorted(mods.items(), key=lambda kv: kv[1], reverse=True)[:2]]
        query = base_key if not top_mods else f"{base_key} {' '.join(top_mods)}"

    return ParsedPoe2Item(
        rarity=rarity,
        name=name,
        base_type=base_type,
        item_level=item_level,
        mods=mods,
        item_signature=sig,
        search_query=query.strip(),
    )


def convert_price_to_exalt(amount: float, currency_name: str) -> float:
    low = str(currency_name or "exalt").strip().lower()
    mult = 1.0
    for key, w in CURRENCY_TO_EXALT.items():
        if key in low:
            mult = w
            break
    return round(max(0.0, float(amount)) * mult, 4)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    fd, tmp_name = tempfile.mkstemp(prefix=".market_price_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


class MarketPriceLearner:
    """Self-learning option-based market price memory updated from '/' trade searches & actual sales."""

    def __init__(
        self,
        root: Path | str,
        *,
        ema_alpha: float = 0.30,
    ) -> None:
        self.root = Path(root)
        self.ema_alpha = max(0.05, min(0.80, float(ema_alpha)))
        self.db_path = self.root / "ppo_trade_experiment" / "market_price_memory.json"
        self._lock = Lock()
        self._records: Dict[str, Dict[str, Any]] = {}
        self._last_lookup: Optional[Dict[str, Any]] = None
        self._load()

    def _load(self) -> None:
        try:
            if not self.db_path.is_file():
                return
            data = json.loads(self.db_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("items"), dict):
                self._records = dict(data["items"])
        except Exception:
            self._records = {}

    def _save_locked(self) -> None:
        payload = {
            "schema": "market_price_memory_v1",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "count": len(self._records),
            "items": self._records,
        }
        try:
            _atomic_write_json(self.db_path, payload)
        except Exception:
            pass

    def record_market_observation(
        self,
        item_signature: str,
        observed_prices_exalt: Sequence[float],
        *,
        search_query: str = "",
    ) -> Dict[str, Any]:
        """Learn market floor & median price from '/' in-game trade search results."""
        valid = sorted(float(p) for p in observed_prices_exalt if type(p) in (int, float) and math.isfinite(float(p)) and float(p) > 0.0)
        if not valid:
            return self.estimate_price(item_signature)
        floor_p = valid[0]
        median_p = valid[len(valid) // 2]
        with self._lock:
            rec = self._records.get(item_signature)
            if rec is None:
                rec = {
                    "signature": item_signature,
                    "search_query": search_query,
                    "ema_exalt": round(median_p, 4),
                    "floor_exalt": round(floor_p, 4),
                    "samples": 1,
                    "sold_count": 0,
                    "unsold_count": 0,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            else:
                a = self.ema_alpha
                rec["ema_exalt"] = round((1.0 - a) * float(rec["ema_exalt"]) + a * median_p, 4)
                rec["floor_exalt"] = round((1.0 - a) * float(rec["floor_exalt"]) + a * floor_p, 4)
                rec["samples"] = int(rec.get("samples", 0)) + 1
                if search_query:
                    rec["search_query"] = search_query
                rec["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._records[item_signature] = rec
            self._save_locked()
            out = self._format_estimate_locked(item_signature)
            self._last_lookup = out
            return out

    def record_sale_outcome(
        self,
        item_signature: str,
        listed_price_exalt: float,
        *,
        sold: bool,
    ) -> Dict[str, Any]:
        """Update price memory from actual NPC Angie market sale (+confirm) or unsold timeout (-10% adjust)."""
        price = max(0.05, float(listed_price_exalt))
        with self._lock:
            rec = self._records.get(item_signature)
            if rec is None:
                rec = {
                    "signature": item_signature,
                    "search_query": "",
                    "ema_exalt": round(price, 4),
                    "floor_exalt": round(price, 4),
                    "samples": 0,
                    "sold_count": 0,
                    "unsold_count": 0,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            a = self.ema_alpha
            if sold:
                rec["ema_exalt"] = round((1.0 - a) * float(rec["ema_exalt"]) + a * price, 4)
                rec["sold_count"] = int(rec.get("sold_count", 0)) + 1
            else:
                # Unsold -> nudge estimate downward by 10% so future listings clear faster
                adjusted = max(0.05, price * 0.90)
                rec["ema_exalt"] = round((1.0 - a) * float(rec["ema_exalt"]) + a * adjusted, 4)
                rec["unsold_count"] = int(rec.get("unsold_count", 0)) + 1
            rec["samples"] = int(rec.get("samples", 0)) + 1
            rec["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._records[item_signature] = rec
            self._save_locked()
            out = self._format_estimate_locked(item_signature)
            self._last_lookup = out
            return out

    def _format_estimate_locked(self, item_signature: str) -> Dict[str, Any]:
        rec = self._records.get(item_signature)
        if rec is None:
            return {
                "signature": item_signature,
                "known": False,
                "estimated_exalt": 0.0,
                "floor_exalt": 0.0,
                "recommended_list_exalt": 0.0,
                "samples": 0,
                "confidence": 0.0,
            }
        samples = int(rec.get("samples", 0))
        conf = round(min(0.95, 1.0 - math.exp(-samples / 4.0)), 4)
        est = float(rec.get("ema_exalt", 0.0))
        floor_p = float(rec.get("floor_exalt", est))
        # Recommend listing slightly below median (or at floor*1.05) for fast turnover
        rec_list = round(max(0.1, min(est, floor_p * 1.05) if floor_p > 0 else est), 2)
        return {
            "signature": item_signature,
            "known": True,
            "estimated_exalt": round(est, 4),
            "floor_exalt": round(floor_p, 4),
            "recommended_list_exalt": rec_list,
            "samples": samples,
            "sold_count": int(rec.get("sold_count", 0)),
            "unsold_count": int(rec.get("unsold_count", 0)),
            "confidence": conf,
        }

    def estimate_price(self, item_signature: str) -> Dict[str, Any]:
        with self._lock:
            out = self._format_estimate_locked(item_signature)
            self._last_lookup = out
            return out

    def compute_craft_ev_margin(self, item_signature: str, *, craft_cost_exalt: float) -> float:
        """Return normalized craft opportunity margin >0 when crafting is cheaper than learned market price."""
        est = self.estimate_price(item_signature)
        if not est["known"] or est["estimated_exalt"] <= 0.0:
            return 0.0
        market_p = float(est["estimated_exalt"])
        margin = (market_p - float(craft_cost_exalt)) / max(1.0, market_p)
        return round(max(-1.0, min(1.0, margin)), 4)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "learned_items": len(self._records),
                "db_path": str(self.db_path),
                "last_lookup": dict(self._last_lookup) if self._last_lookup is not None else None,
            }
