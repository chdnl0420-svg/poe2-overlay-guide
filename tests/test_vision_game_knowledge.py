import json
from play_runtime.vision_game_knowledge import (
    DEFAULT_CURRENCY_RATES_EX,
    GameKnowledgeBase,
    normalize_currency_key,
)


def test_offline_knowledge_base_works_without_json_files_or_network(tmp_path):
    empty_data = tmp_path / "missing_data"
    cache_path = tmp_path / "cache" / "rates.json"
    kb = GameKnowledgeBase(data_dir=empty_data, cache_path=cache_path)

    # 1) Offline currency conversion & fallback
    snap = kb.get_rate_snapshot()
    assert snap.source == "offline_fallback"
    assert snap.to_exalted("divine", 1.0) == DEFAULT_CURRENCY_RATES_EX["divine"]
    assert snap.to_exalted("카오스 오브", 10.0) == round(10.0 * DEFAULT_CURRENCY_RATES_EX["chaos"], 4)
    assert normalize_currency_key("디바인") == "divine"

    # 2) Base item & expected crafting cost catalog (0ms lookup)
    good_bow = kb.evaluate_base_item("쌍줄 활", ilvl=81, slot="bow")
    assert good_bow.matched is True
    assert good_bow.is_high_value_base is True
    assert good_bow.base_opportunity_cost_ex > 0.0
    assert good_bow.expected_good_craft_value_ex > good_bow.base_opportunity_cost_ex

    low_ilvl_bow = kb.evaluate_base_item("쌍줄 활", ilvl=45, slot="bow")
    assert low_ilvl_bow.is_high_value_base is False
    assert low_ilvl_bow.ilvl_meets_high_tier is False

    widowhail_base = kb.evaluate_base_item("조잡한 활", ilvl=81, slot="bow")
    assert widowhail_base.is_high_value_base is False

    t1_cost = kb.estimate_craft_expected_cost({"alchemy": 1, "exalted": 2}, target_tier="T1", ilvl=82)
    t3_cost = kb.estimate_craft_expected_cost({"alchemy": 1, "exalted": 2}, target_tier="T3", ilvl=82)
    assert t1_cost > t3_cost > 0.0

    # 3) Passive tree + Weapon Set I/II + Gem synergy catalog
    dps_syn = kb.get_passive_synergy_recommendations(axis="dps", weapon_family="bow", weapon_set="I")
    assert dps_syn and dps_syn[0].weapon_set == "I"
    assert any("저격" in g for g in dps_syn[0].active_gems_ko)

    clear_syn = kb.get_passive_synergy_recommendations(axis="clear_speed", weapon_family="bow", weapon_set="II")
    assert clear_syn and clear_syn[0].weapon_set == "II"
    assert any("얼음 화살" in g for g in clear_syn[0].active_gems_ko)

    # 4) Endgame content profitability vs risk catalog
    ranked_t1 = kb.rank_contents_by_safety_and_profit(current_tier=1, max_risk=0.40)
    assert ranked_t1 and ranked_t1[0].content_type == "atlas_standard"
    ranked_t8 = kb.rank_contents_by_safety_and_profit(current_tier=8, max_risk=0.70)
    assert ranked_t8[0].content_type == "breach"


def test_knowledge_base_live_cache_refresh_and_repo_data_enrichment(tmp_path):
    cache_path = tmp_path / "knowledge_price_cache.json"

    class _FakeQuote:
        found = True
        exalt_value = 99.0
        source = "fake_live"

    class _FakeClient:
        def get_current_league_info(self):
            return ("Dawn of the Hunt", 75.0)

        def _get_currency_table(self, _league):
            return [
                {"Text": "Chaos Orb", "CurrentPrice": 0.25},
                {"Text": "Orb of Alchemy", "CurrentPrice": 0.5},
            ]

        def lookup(self, item_name, item_class="", rarity=""):
            return _FakeQuote()

    kb = GameKnowledgeBase(cache_path=cache_path)
    # Repo data enrichment check (item_eval_rules.json + skill_gem_guide.json)
    assert len(kb.get_slot_good_mods("bow")) >= 3

    snap = kb.refresh_rates(client=_FakeClient())
    assert snap.source == "poe2scout_live"
    assert snap.league == "Dawn of the Hunt"
    assert snap.rate_of("divine") == 75.0
    assert snap.rate_of("chaos") == 0.25
    assert cache_path.is_file()

    # Reload from disk cache even if network fails later
    class _BrokenClient:
        def get_current_league_info(self):
            raise RuntimeError("offline")

    kb2 = GameKnowledgeBase(cache_path=cache_path)
    assert kb2.get_rate_snapshot().source == "cached"
    assert kb2.get_rate_snapshot().rate_of("divine") == 75.0
    still_cached = kb2.refresh_rates(client=_BrokenClient())
    assert still_cached.rate_of("divine") == 75.0

    # Market price resolution: quote -> client -> offline catalog
    px_q, src_q = kb2.lookup_item_market_price_ex("임의 활", market_quote=12.5)
    assert px_q == 12.5 and src_q == "provided_quote"
    px_c, src_c = kb2.lookup_item_market_price_ex("쌍줄 활", client=_FakeClient())
    assert px_c == 99.0 and src_c == "fake_live"
    px_o, src_o = kb2.lookup_item_market_price_ex("과부우박")
    assert px_o == 3.0 and src_o == "offline_catalog"
