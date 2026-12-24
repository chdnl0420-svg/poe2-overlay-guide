"""Market-price-scaled currency reward multipliers for Exalted, Chaos, and Divine Orbs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

BASE_EXALTED_POINTS = 1000
MIN_CURRENCY_MULTIPLIER = 0.1
MAX_CURRENCY_MULTIPLIER = 100.0
RATES_CACHE_FILENAME = "currency_rates_cache.json"

DEFAULT_CURRENCY_MULTIPLIERS: dict[str, float] = {
    "exalted": 1.0,
    "chaos": 5.0,
    "divine": 50.0,
}

CURRENCY_NAME_ALIASES: dict[str, frozenset[str]] = {
    "exalted": frozenset({
        "exalted",
        "exalted orb",
        "엑잘티드 오브",
        "엑잘티드오브",
        "엑잘",
    }),
    "chaos": frozenset({
        "chaos",
        "chaos orb",
        "카오스 오브",
        "카오스오브",
        "카오스",
    }),
    "divine": frozenset({
        "divine",
        "divine orb",
        "신성한 오브",
        "신성한오브",
        "디바인 오브",
        "디바인오브",
        "디바인",
    }),
}

_ALIAS_TO_KEY: dict[str, str] = {
    alias.casefold(): key
    for key, aliases in CURRENCY_NAME_ALIASES.items()
    for alias in aliases
}


def normalize_currency_key(name: Any) -> str | None:
    if not isinstance(name, str):
        return None
    cleaned = " ".join(name.strip().split()).casefold()
    if not cleaned:
        return None
    return _ALIAS_TO_KEY.get(cleaned)


def is_supported_currency_name(name: Any) -> bool:
    return normalize_currency_key(name) is not None


def _clamp_multiplier(value: Any, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    num = float(value)
    if not math.isfinite(num) or num <= 0.0:
        return default
    return max(MIN_CURRENCY_MULTIPLIER, min(MAX_CURRENCY_MULTIPLIER, num))


def _extract_from_currency_table(currency_table: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    extracted: dict[str, float] = {}
    for row in currency_table:
        if not isinstance(row, Mapping):
            continue
        raw_name = row.get("Name") or row.get("Text") or row.get("name") or row.get("text")
        key = normalize_currency_key(raw_name)
        if key is None:
            continue
        if key == "exalted":
            extracted["exalted"] = 1.0
            continue
        for field in ("ExaltedValue", "exaltedValue", "exalted_value", "ExaltValue", "exalt_value", "rate"):
            val = row.get(field)
            if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
                extracted[key] = float(val)
                break
    return extracted


def _load_local_rates_cache(root: Path | None) -> dict[str, float]:
    if root is None:
        return {}
    try:
        cache_path = Path(root) / RATES_CACHE_FILENAME
        if not cache_path.is_file():
            return {}
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        raw = data.get("multipliers") if isinstance(data.get("multipliers"), dict) else data
        out: dict[str, float] = {}
        for k, v in raw.items():
            norm = normalize_currency_key(k)
            if norm is not None and not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
                out[norm] = float(v)
        return out
    except Exception:
        return {}


def resolve_currency_multipliers(
    *,
    rates: Mapping[str, Any] | None = None,
    currency_table: Sequence[Mapping[str, Any]] | None = None,
    root: Path | None = None,
) -> dict[str, float]:
    merged: dict[str, float] = dict(DEFAULT_CURRENCY_MULTIPLIERS)
    if root is not None:
        merged.update(_load_local_rates_cache(root))
    if currency_table:
        merged.update(_extract_from_currency_table(currency_table))
    if rates:
        for k, v in rates.items():
            norm = normalize_currency_key(k)
            if norm is not None:
                merged[norm] = _clamp_multiplier(v, merged[norm])
    return {
        "exalted": 1.0,
        "chaos": _clamp_multiplier(merged.get("chaos"), DEFAULT_CURRENCY_MULTIPLIERS["chaos"]),
        "divine": _clamp_multiplier(merged.get("divine"), DEFAULT_CURRENCY_MULTIPLIERS["divine"]),
    }


def points_per_currency(
    currency_name: Any,
    *,
    multipliers: Mapping[str, float] | None = None,
    base_points: int = BASE_EXALTED_POINTS,
) -> int:
    key = normalize_currency_key(currency_name)
    if key is None:
        return 0
    mults = multipliers if multipliers is not None else DEFAULT_CURRENCY_MULTIPLIERS
    mult = _clamp_multiplier(mults.get(key), DEFAULT_CURRENCY_MULTIPLIERS[key])
    if key == "exalted":
        mult = 1.0
    return max(1, int(round(base_points * mult)))


def score_currency_pickup(
    currency_name: Any,
    quantity: int = 1,
    *,
    multipliers: Mapping[str, float] | None = None,
    base_points: int = BASE_EXALTED_POINTS,
) -> int:
    if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity <= 0:
        return 0
    return points_per_currency(currency_name, multipliers=multipliers, base_points=base_points) * quantity


def refresh_currency_rates_cache(root: Path, league: str, *, client: Any = None) -> dict[str, float]:
    """Fetch live currency table via TradePriceClient and persist normalized multipliers locally."""
    table = None
    try:
        if client is None:
            from trade_price import TradePriceClient
            client = TradePriceClient()
        if hasattr(client, "_get_currency_table"):
            table = client._get_currency_table(league)
    except Exception:
        table = None
    mults = resolve_currency_multipliers(currency_table=table, root=root)
    try:
        cache_path = Path(root) / RATES_CACHE_FILENAME
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"league": league, "multipliers": mults}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except Exception:
        pass
    return mults
