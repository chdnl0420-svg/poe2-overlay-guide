import json
import pytest

from play_runtime import currency_rewards as cr
from play_runtime import exalted_rewards as er


def _evidence(conf=0.99):
    return {
        "ocr_confidence": conf,
        "ocr_ambiguous": False,
        "source_kind": "stash_and_inventory_ocr",
    }


def _snapshot(tabs, inv):
    return {
        "all_tabs_confirmed": True,
        "stash_tabs": dict(tabs),
        "stash_total_exalted": sum(tabs.values()),
        "inventory_exalted": inv,
    }


def test_normalize_currency_key_supports_exalted_chaos_divine_ko_and_en():
    assert cr.normalize_currency_key("Exalted Orb") == "exalted"
    assert cr.normalize_currency_key("엑잘티드 오브") == "exalted"
    assert cr.normalize_currency_key("엑잘") == "exalted"
    assert cr.normalize_currency_key("Chaos Orb") == "chaos"
    assert cr.normalize_currency_key("카오스 오브") == "chaos"
    assert cr.normalize_currency_key("카오스오브") == "chaos"
    assert cr.normalize_currency_key("카오스") == "chaos"
    assert cr.normalize_currency_key("Divine Orb") == "divine"
    assert cr.normalize_currency_key("신성한 오브") == "divine"
    assert cr.normalize_currency_key("디바인 오브") == "divine"
    assert cr.normalize_currency_key("디바인오브") == "divine"
    assert cr.normalize_currency_key("디바인") == "divine"
    assert cr.normalize_currency_key("Orb of Transmutation") is None
    assert cr.normalize_currency_key("") is None


def test_resolve_currency_multipliers_from_trade_table_and_cap():
    table = [
        {"Name": "Exalted Orb", "ExaltedValue": 1.0},
        {"Name": "Chaos Orb", "ExaltedValue": 6.5},
        {"Name": "Divine Orb", "ExaltedValue": 42.0},
    ]
    mults = cr.resolve_currency_multipliers(currency_table=table)
    assert mults["exalted"] == pytest.approx(1.0)
    assert mults["chaos"] == pytest.approx(6.5)
    assert mults["divine"] == pytest.approx(42.0)

    assert cr.points_per_currency("엑잘티드 오브", multipliers=mults) == 1000
    assert cr.points_per_currency("카오스 오브", multipliers=mults) == 6500
    assert cr.points_per_currency("디바인 오브", multipliers=mults) == 42000

    # Extreme values must be safely clamped to [0.1, 100.0] to prevent training explosion
    extreme = cr.resolve_currency_multipliers(rates={"exalted": 1.0, "chaos": 0.001, "divine": 9999.0})
    assert extreme["chaos"] == pytest.approx(cr.MIN_CURRENCY_MULTIPLIER)
    assert extreme["divine"] == pytest.approx(cr.MAX_CURRENCY_MULTIPLIER)
    assert cr.points_per_currency("Divine Orb", multipliers=extreme) == 100_000


def test_resolve_currency_multipliers_reads_local_cache_and_falls_back(tmp_path):
    # Fallback defaults when no cache exists
    defaults = cr.resolve_currency_multipliers(root=tmp_path)
    assert defaults["exalted"] == pytest.approx(1.0)
    assert defaults["chaos"] == pytest.approx(cr.DEFAULT_CURRENCY_MULTIPLIERS["chaos"])
    assert defaults["divine"] == pytest.approx(cr.DEFAULT_CURRENCY_MULTIPLIERS["divine"])

    # Local cache file overrides defaults offline
    cache_path = tmp_path / cr.RATES_CACHE_FILENAME
    cache_path.write_text(
        json.dumps({"multipliers": {"exalted": 1.0, "chaos": 8.0, "divine": 60.0}}),
        encoding="utf-8",
    )
    loaded = cr.resolve_currency_multipliers(root=tmp_path)
    assert loaded["chaos"] == pytest.approx(8.0)
    assert loaded["divine"] == pytest.approx(60.0)


def test_evaluate_evidence_credits_chaos_and_divine_by_market_multiplier(tmp_path):
    (tmp_path / cr.RATES_CACHE_FILENAME).write_text(
        json.dumps({"multipliers": {"exalted": 1.0, "chaos": 6.0, "divine": 50.0}}),
        encoding="utf-8",
    )
    d_chaos = "a" * 64
    d_divine = "b" * 64
    events = [
        {
            "schema_version": 1,
            "event_id": "e1",
            "transaction_id": "tx1",
            "timestamp": 1.0,
            "league": "Standard",
            "account_id": "acc1",
            "character_id": "char1",
            "event_type": "baseline_snapshot",
            "evidence": _evidence(),
            "snapshot": _snapshot({"currency": 10}, 0),
        },
        {
            "schema_version": 1,
            "event_id": "e2",
            "transaction_id": "tx2",
            "timestamp": 2.0,
            "league": "Standard",
            "account_id": "acc1",
            "character_id": "char1",
            "event_type": "currency_receipt",
            "provenance_id": "prov-chaos-1",
            "source_type": "monster_drop",
            "currency_name": "카오스 오브",
            "quantity": 2,
            "frame_digest": d_chaos,
            "evidence": _evidence(),
            "receipt_evidence": {"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 2},
            "snapshot": _snapshot({"currency": 12}, 0),
        },
        {
            "schema_version": 1,
            "event_id": "e3",
            "transaction_id": "tx3",
            "timestamp": 3.0,
            "league": "Standard",
            "account_id": "acc1",
            "character_id": "char1",
            "event_type": "currency_receipt",
            "provenance_id": "prov-divine-1",
            "source_type": "monster_drop",
            "currency_name": "디바인 오브",
            "quantity": 1,
            "frame_digest": d_divine,
            "evidence": _evidence(),
            "receipt_evidence": {"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 1},
            "snapshot": _snapshot({"currency": 13}, 0),
        },
    ]
    with (tmp_path / er.EVIDENCE_FILENAME).open("w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    sidecar = er.evaluate_evidence(tmp_path)
    assert sidecar["points_by_digest"][d_chaos] == 12_000   # 2 * 6.0 * 1000
    assert sidecar["points_by_digest"][d_divine] == 50_000  # 1 * 50.0 * 1000
    assert sidecar["total_points"] == 62_000
