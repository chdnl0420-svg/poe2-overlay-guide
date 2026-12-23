from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import in_app_game_views
from PySide6 import QtWidgets

ROOT = Path(__file__).resolve().parent.parent


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _find_tornado_row(widget: QtWidgets.QWidget) -> QtWidgets.QFrame:
    rows = [
        row
        for row in widget.skill_rows
        if any("회오리 사격" in lbl.text() for lbl in row.findChildren(QtWidgets.QLabel))
    ]
    assert len(rows) == 1
    return rows[0]


def _extract_slot_entries(row: QtWidgets.QFrame) -> list[dict[str, str]]:
    layout = row.layout()
    assert layout is not None
    entries: list[dict[str, str]] = []
    for idx in range(2, layout.count()):
        item = layout.itemAt(idx)
        slot_w = item.widget() if item is not None else None
        if slot_w is None:
            continue
        slot_lay = slot_w.layout()
        assert slot_lay is not None and slot_lay.count() >= 2
        lbl_sup = slot_lay.itemAt(1).widget()
        assert isinstance(lbl_sup, QtWidgets.QLabel)
        tier_badge = ""
        if slot_lay.count() >= 3:
            lbl_tier = slot_lay.itemAt(2).widget()
            if isinstance(lbl_tier, QtWidgets.QLabel):
                tier_badge = lbl_tier.text().strip()
        entries.append(
            {
                "label": lbl_sup.text().strip(),
                "tier_badge": tier_badge,
                "tooltip": slot_w.toolTip(),
            }
        )
    return entries


def _write_custom_store_dir(td: str, tornado_patch: dict) -> Path:
    ddir = Path(td)
    for fn in ("acts_zones.json", "passive_progression.json", "item_eval_rules.json", "passive_tree_layout.json"):
        src = ROOT / "data" / fn
        if src.is_file():
            (ddir / fn).write_text(src.read_text(encoding="utf-8-sig"), encoding="utf-8")
    custom_sgg = json.loads((ROOT / "data" / "skill_gem_guide.json").read_text(encoding="utf-8-sig"))
    for g in custom_sgg["gems"]:
        if g.get("id") == "tornado_shot":
            g.update(tornado_patch)
    (ddir / "skill_gem_guide.json").write_text(
        json.dumps(custom_sgg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return ddir


def test_poe2db_verified_support_tiers_and_existing_tiers():
    from gem_cutting_overlay import get_gem_uncut_requirement

    expected = [
        ("지속시간 연장 I", 1, 1, "미가공 보조 1등급", "미가공 보조 젬 1등급 (Lv.1)"),
        ("힘줄 절단", 2, 14, "미가공 보조 2등급", "미가공 보조 젬 2등급 (Lv.14+)"),
        ("지속시간 연장 II", 3, 31, "미가공 보조 3등급", "미가공 보조 젬 3등급 (Lv.31+)"),
        ("효율 II", 4, 41, "미가공 보조 4등급", "미가공 보조 젬 4등급 (Lv.41+)"),
        ("빠른 공격 I", 1, 1, "미가공 보조 1등급", "미가공 보조 젬 1등급 (Lv.1)"),
        ("효율 I", 2, 14, "미가공 보조 2등급", "미가공 보조 젬 2등급 (Lv.14+)"),
        ("요지부동 II", 3, 31, "미가공 보조 3등급", "미가공 보조 젬 3등급 (Lv.31+)"),
        ("완벽", 4, 41, "미가공 보조 4등급", "미가공 보조 젬 4등급 (Lv.41+)"),
    ]
    for name, tier, char_lv, short_badge, full_label in expected:
        req = get_gem_uncut_requirement(name)
        assert req["kind"] == "support"
        assert req["uncut_level"] == tier
        assert req["char_level"] == char_lv
        assert req["short_badge"] == short_badge
        assert req["full_label"] == full_label
        req_with_lv = get_gem_uncut_requirement(f"{name}(Lv.{char_lv})")
        assert req_with_lv["uncut_level"] == tier
        assert req_with_lv["char_level"] == char_lv


def test_tornado_support_slots_and_tooltips_at_levels_40_41_46_65():
    from data_loader import GuideDataStore
    from in_app_game_views import InAppSkillGuideWidget, derive_default_deadeye_skills

    app = _app()
    store = GuideDataStore()

    derived_40 = derive_default_deadeye_skills(40, store)
    assert all(g["id"] != "tornado_shot" for g in derived_40["active_core"])

    widget = InAppSkillGuideWidget(store=store)
    try:
        widget.set_level(40)
        app.processEvents()
        assert not any(
            "회오리 사격" in lbl.text()
            for row in widget.skill_rows
            for lbl in row.findChildren(QtWidgets.QLabel)
        )
        assert not widget.is_bow_gem_recommended("회오리 사격")

        expected_supports = [
            "지속시간 연장 II(Lv.31)",
            "힘줄 절단(Lv.14)",
            "효율 II(Lv.41)",
        ]
        for lv in (41, 46, 65):
            derived = derive_default_deadeye_skills(lv, store)
            tornado_core = next(g for g in derived["active_core"] if g["id"] == "tornado_shot")
            assert tornado_core["supports"] == expected_supports
            assert derived["tornado_meta"]["supports"] == expected_supports

            widget.set_level(lv)
            app.processEvents()
            assert widget.is_bow_gem_recommended("회오리 사격")

            row = _find_tornado_row(widget)
            slots = _extract_slot_entries(row)
            assert len(slots) == 5
            active_slots = [s for s in slots if s["label"] != "빈 소켓"]
            empty_slots = [s for s in slots if s["label"] == "빈 소켓"]
            assert len(active_slots) == 3
            assert len(empty_slots) == 2
            assert [s["label"] for s in active_slots] == expected_supports
            assert [s["tier_badge"] for s in active_slots] == [
                "미가공 보조 3등급",
                "미가공 보조 2등급",
                "미가공 보조 4등급",
            ]
            assert all("지속시간 연장 I(" not in s["label"] for s in active_slots)
            assert all("Lv.1)" not in s["label"] for s in active_slots)

            pd2_tip = active_slots[0]["tooltip"]
            assert "지속시간 연장 II" in pd2_tip
            assert "미가공 보조 젬 3등급 (Lv.31+)" in pd2_tip
            assert "지속시간 연장 I" in pd2_tip
            assert "교체" in pd2_tip
            assert "·" not in pd2_tip

            maim_tip = active_slots[1]["tooltip"]
            assert "미가공 보조 젬 2등급 (Lv.14+)" in maim_tip

            eff2_tip = active_slots[2]["tooltip"]
            assert "미가공 보조 젬 4등급 (Lv.41+)" in eff2_tip

            bow_card_tip = widget.bow_gem_cards["회오리 사격"].toolTip()
            assert "지속시간 연장 II(Lv.31)" in bow_card_tip
            assert "힘줄 절단(Lv.14)" in bow_card_tip
            assert "효율 II(Lv.41)" in bow_card_tip
            assert "지속시간 연장 I(Lv.1)" not in bow_card_tip
    finally:
        widget.close()
        app.processEvents()


def test_lower_level_fallback_and_custom_supports_and_json_cutting_progression():
    from data_loader import GuideDataStore
    from gem_guide import evaluate_gem_clipboard
    from in_app_game_views import InAppSkillGuideWidget, derive_default_deadeye_skills

    raw_guide = json.loads((ROOT / "data" / "skill_gem_guide.json").read_text(encoding="utf-8-sig"))
    raw_tornado = next(g for g in raw_guide["gems"] if g["id"] == "tornado_shot")
    assert raw_tornado["recommended_supports"] == [
        "지속시간 연장 I",
        "힘줄 절단",
        "지속시간 연장 II",
        "효율 II",
    ]

    ts_clip = "아이템 종류: 스킬 젬\n아이템 희귀도: 젬\n회오리 사격\n--------\n레벨: 11\n"
    for lv in (41, 46):
        eval_res = evaluate_gem_clipboard(ts_clip, level=lv)
        assert eval_res is not None
        assert eval_res["recommended_supports"] == [
            "지속시간 연장 I",
            "힘줄 절단",
            "지속시간 연장 II",
            "효율 II",
        ]

    app = _app()
    with tempfile.TemporaryDirectory() as td_low:
        ddir_low = _write_custom_store_dir(
            td_low,
            {
                "min_level": 20,
                "recommended_supports": ["지속시간 연장 I", "힘줄 절단", "지속시간 연장 II", "효율 II"],
            },
        )
        store_low = GuideDataStore(data_dir=ddir_low)
        derived_20 = derive_default_deadeye_skills(20, store_low)
        assert derived_20["tornado_meta"]["supports"] == [
            "지속시간 연장 I(Lv.1)",
            "힘줄 절단(Lv.14)",
            "효율 II(Lv.41)",
        ]
        derived_31 = derive_default_deadeye_skills(31, store_low)
        assert derived_31["tornado_meta"]["supports"] == [
            "지속시간 연장 II(Lv.31)",
            "힘줄 절단(Lv.14)",
            "효율 II(Lv.41)",
        ]

    with tempfile.TemporaryDirectory() as td_custom:
        ddir_custom = _write_custom_store_dir(
            td_custom,
            {
                "min_level": 41,
                "recommended_supports": ["빠른 공격 I", "효율 I", "범위 확대 I"],
            },
        )
        store_custom = GuideDataStore(data_dir=ddir_custom)
        widget = InAppSkillGuideWidget(store=store_custom)
        try:
            widget.set_level(46)
            app.processEvents()
            row = _find_tornado_row(widget)
            slots = [s for s in _extract_slot_entries(row) if s["label"] != "빈 소켓"]
            assert [s["label"] for s in slots] == [
                "빠른 공격 I(Lv.1)",
                "효율 I(Lv.14)",
                "범위 확대 I(Lv.1)",
            ]
        finally:
            widget.close()
            app.processEvents()
