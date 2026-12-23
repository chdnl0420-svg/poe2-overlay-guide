from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import in_app_game_views  # noqa: E402
from PySide6 import QtWidgets  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _collect_widget_text(widget: QtWidgets.QWidget) -> str:
    parts = []
    for lbl in widget.findChildren(QtWidgets.QLabel):
        txt = lbl.text().strip()
        if txt:
            parts.append(txt)
    for btn in widget.findChildren(QtWidgets.QAbstractButton):
        txt = btn.text().strip()
        if txt:
            parts.append(txt)
    return "\n".join(parts)


def test_skill_tab_lv46_derives_deadeye_trio_from_store_and_tornado_alias():
    from data_loader import GuideDataStore
    from in_app_game_views import InAppSkillGuideWidget, build_gem_tooltip

    app = _app()
    store = GuideDataStore()
    widget = InAppSkillGuideWidget(store=store)
    try:
        widget.set_level(46)
        app.processEvents()

        row_texts = "\n".join(_collect_widget_text(row) for row in widget.skill_rows)
        assert "얼음 화살" in row_texts
        assert "저격" in row_texts
        assert "회오리 사격" in row_texts
        assert "민첩 74" in row_texts
        assert "미가공 스킬 11레벨" in row_texts
        assert "미가공 스킬 5레벨" in row_texts
        assert "미가공 스킬 3레벨" in row_texts
        assert "얼어붙는 포화" not in row_texts
        assert "초치명타" not in row_texts
        assert "치명타" not in row_texts

        assert widget.is_bow_gem_recommended("얼음 화살")
        assert widget.is_bow_gem_recommended("저격")
        assert widget.is_bow_gem_recommended("회오리 사격")
        assert not widget.is_bow_gem_recommended("얼어붙는 포화")

        footer = widget.lbl_skills_footer.text()
        assert "회오리" in footer
        assert "얼음 화살" in footer
        assert "저격" in footer
        assert "사선" in footer or "비켜" in footer
        assert "직접 명중" in footer
        assert "동결 소모" in footer
        assert "2배" not in footer
        assert "두 배" not in footer
        assert "·" not in footer

        banner = widget.lbl_skills_banner.text()
        assert "41~64" in banner or "41-64" in banner
        assert "·" not in banner

        alias_tip = build_gem_tooltip("토네이도")
        assert "회오리 사격" in alias_tip
        assert "민첩 74" in alias_tip
        assert "미가공 스킬 젬 11레벨" in alias_tip
        assert "2배" not in alias_tip
        assert "·" not in alias_tip

        widget.set_level(15)
        app.processEvents()
        assert widget.is_bow_gem_recommended("얼음 화살")
        assert widget.is_bow_gem_recommended("저격")
        assert not widget.is_bow_gem_recommended("회오리 사격")
    finally:
        widget.close()
        app.processEvents()


def test_skill_tab_reads_updated_store_data_dir():
    from data_loader import GuideDataStore
    from in_app_game_views import InAppSkillGuideWidget

    app = _app()
    with tempfile.TemporaryDirectory() as td:
        ddir = Path(td)
        for fn in ("acts_zones.json", "passive_progression.json", "item_eval_rules.json", "passive_tree_layout.json"):
            src = ROOT / "data" / fn
            if src.is_file():
                (ddir / fn).write_text(src.read_text(encoding="utf-8-sig"), encoding="utf-8")
        custom_sgg = json.loads((ROOT / "data" / "skill_gem_guide.json").read_text(encoding="utf-8-sig"))
        for g in custom_sgg["gems"]:
            if g.get("id") == "tornado_shot":
                g["min_level"] = 41
                g["req_dex"] = 74
                g["uncut_level"] = 11
                g["aliases"] = list(g.get("aliases", [])) + ["토네이도"]
                g["recommended_supports"] = ["빠른 공격 I", "효율 I", "범위 확대 I"]
        (ddir / "skill_gem_guide.json").write_text(
            json.dumps(custom_sgg, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        store = GuideDataStore(data_dir=ddir)
        widget = InAppSkillGuideWidget(store=store)
        try:
            widget.set_level(46)
            app.processEvents()
            tornado_rows = [r for r in widget.skill_rows if "회오리 사격" in _collect_widget_text(r)]
            assert len(tornado_rows) == 1
            tornado_txt = _collect_widget_text(tornado_rows[0])
            assert "범위 확대 I" in tornado_txt
            assert "민첩 74" in tornado_txt
        finally:
            widget.close()
            app.processEvents()


def test_passive_stages_nonoverlap_visible_route_grows_and_default_not_overridden():
    from data_loader import GuideDataStore
    from in_app_game_views import InAppPassiveTreeWidget

    app = _app()
    store = GuideDataStore()
    stages = store.get_passive_stages()
    assert len(stages) == 6
    expected_stage_ids = [s["id"] for s in stages]

    widget = InAppPassiveTreeWidget(store=store)
    try:
        checks = [
            (1, expected_stage_ids[0]),
            (13, expected_stage_ids[0]),
            (14, expected_stage_ids[1]),
            (40, expected_stage_ids[1]),
            (41, expected_stage_ids[2]),
            (46, expected_stage_ids[2]),
            (64, expected_stage_ids[2]),
            (65, expected_stage_ids[3]),
            (79, expected_stage_ids[3]),
            (80, expected_stage_ids[4]),
            (89, expected_stage_ids[4]),
            (90, expected_stage_ids[5]),
            (95, expected_stage_ids[5]),
        ]
        counts_by_stage = {}
        for lv, exp_sid in checks:
            widget.set_build_state(level=lv, allocated_ids=set())
            assert widget._active_stage_id == exp_sid, f"Lv.{lv} expected {exp_sid}, got {widget._active_stage_id}"
            assert widget.canvas.target_ids.issubset(set(widget.canvas.nodes_dict.keys()))
            counts_by_stage[exp_sid] = len(widget.canvas.target_ids)

        ordered_counts = [counts_by_stage[sid] for sid in expected_stage_ids]
        assert ordered_counts == sorted(ordered_counts)
        assert len(set(ordered_counts)) == 6, f"Route must grow across all 6 stages: {ordered_counts}"

        widget.set_build_state(level=46, allocated_ids=set())
        guide_txt = widget.lbl_active_skills_guide.text()
        assert "얼음 화살" in guide_txt
        assert "저격" in guide_txt
        assert "회오리 사격" in guide_txt
        assert "Lv.41~64" in guide_txt
        assert "얼어붙는 포화" not in guide_txt
        assert "치명타" not in guide_txt
        assert "2배" not in guide_txt
        assert "·" not in guide_txt

        layout_data = json.loads((ROOT / "data" / "passive_tree_layout.json").read_text(encoding="utf-8-sig"))
        mutated_default = dict(layout_data)
        mutated_default["source"] = "POE2 default deadeye layout"
        widget.reload_from_layout(mutated_default, level=46)
        assert widget._imported_targets is None
        assert len(widget.canvas.target_ids) == counts_by_stage[expected_stage_ids[2]]

        widget.set_build_state(level=15, allocated_ids=set())
        assert len(widget.canvas.target_ids) == counts_by_stage[expected_stage_ids[1]]
    finally:
        widget.close()
        app.processEvents()


def test_gear_tab_and_buy_guide_lv46_grounded_no_mandatory_uniques_or_late_crit():
    from data_loader import GuideDataStore
    from in_app_game_views import InAppEquipmentPaperdollWidget
    from overlay_ui import build_level_buy_recommendations

    app = _app()
    store = GuideDataStore()
    widget = InAppEquipmentPaperdollWidget(store=store)
    try:
        widget.update_gear(level=46, equipped_items={})
        app.processEvents()

        all_slot_text = "\n".join(btn.text() for btn in widget.slot_widgets.values())
        for forbidden_unique in ("과부우박", "방랑벽", "전율강철", "기발함", "헤드헌터", "지혜와 행동의 손아귀", "폴시르켈른"):
            assert forbidden_unique not in all_slot_text, f"Lv.46 slot should not force {forbidden_unique}"

        widget.select_slot("bow")
        bow_detail = widget.lbl_slot_detail.text()
        assert "물리" in bow_detail
        assert "80%" in bow_detail
        assert "공격 속도" in bow_detail
        assert "투사체 스킬 레벨" in bow_detail
        assert "치명타" not in bow_detail
        assert "과부우박" not in bow_detail
        assert "얼어붙는 포화" not in bow_detail
        assert "·" not in bow_detail

        widget.select_slot("quiver")
        quiver_detail = widget.lbl_slot_detail.text()
        assert "공격 속도" in quiver_detail
        assert "투사체 스킬 레벨" in quiver_detail
        assert "치명타" not in quiver_detail
        assert "·" not in quiver_detail

        widget.select_slot("body")
        body_detail = widget.lbl_slot_detail.text()
        assert "생명력" in body_detail
        assert "회피" in body_detail
        assert "저항" in body_detail
        assert "·" not in body_detail
    finally:
        widget.close()
        app.processEvents()

    recs_46 = "\n".join(build_level_buy_recommendations(46, {}))
    assert "물리" in recs_46
    assert "80%" in recs_46
    assert "화살통" in recs_46
    assert "생명력" in recs_46
    assert "회피" in recs_46
    assert "저항" in recs_46
    assert "치명타" not in recs_46
    assert "과부우박" not in recs_46
    assert "얼어붙는 포화" not in recs_46
    assert "·" not in recs_46


def test_roadmap_lv46_not_overridden_by_endgame_and_preserves_alternate_builds():
    from in_app_game_views import FINAL_BUILD_TARGETS, InAppBuildRoadmapWidget

    app = _app()
    assert len(FINAL_BUILD_TARGETS) == 3

    widget = InAppBuildRoadmapWidget(level=46, exalted=5, divine=0)
    try:
        app.processEvents()
        assert widget._rec["current_stage"]["id"] == "stage2_act4_6"
        cards_text = "\n".join(_collect_widget_text(c) for c in widget.upgrade_cards)
        assert "물리" in cards_text
        assert "80%" in cards_text
        assert "화살통" in cards_text
        assert "회오리 사격" in cards_text
        assert "과부우박" not in cards_text
        assert "치명타" not in cards_text
        assert "얼어붙는 포화" not in cards_text
        assert "·" not in cards_text

        cur_guide = widget.lbl_current_level_guide.text()
        assert "얼음 화살" in cur_guide
        assert "저격" in cur_guide
        assert "회오리 사격" in cur_guide
        assert "직접 명중" in cur_guide
        assert "2배" not in cur_guide
        assert "치명타" not in cur_guide
        assert "·" not in cur_guide

        widget.cmb_target_build.setCurrentIndex(1)
        app.processEvents()
        assert "HoWA" in widget.lbl_rotation_title.text()
        assert "물리" in "\n".join(_collect_widget_text(c) for c in widget.upgrade_cards)
        assert "HoWA" not in widget.lbl_current_level_guide.text()
    finally:
        widget.close()
        app.processEvents()


def test_overlay_ui_lv46_trio_display_and_imported_build_preservation():
    from overlay_ui import Poe2OverlayWindow

    app = _app()
    with tempfile.TemporaryDirectory() as td:
        with (
            patch.dict(os.environ, {"LOCALAPPDATA": td}),
            patch("overlay_ui.load_user_state", return_value={"equipped_items": {}, "allocated_passive_ids": []}),
            patch("overlay_ui.save_user_state"),
        ):
            win = Poe2OverlayWindow()
            try:
                win._set_level(46)
                app.processEvents()

                skill_txt = _collect_widget_text(win.in_app_skill_view)
                assert "얼음 화살" in skill_txt
                assert "저격" in skill_txt
                assert "회오리 사격" in skill_txt

                passive_txt = _collect_widget_text(win.passive_container)
                assert "얼음 화살" in passive_txt
                assert "저격" in passive_txt
                assert "회오리 사격" in passive_txt
                assert win.in_app_passive_tree._active_stage_id == "stage3_act4_6_freeze_complete"

                gear_guide_txt = "\n".join(lbl.text() for lbl in win._gear_guide_row_labels)
                assert "80%" in gear_guide_txt
                assert "물리" in gear_guide_txt
                assert "치명타" not in gear_guide_txt
                assert "쌍둥이 활" not in gear_guide_txt
                assert "·" not in gear_guide_txt
                assert "치명타" not in win.lbl_gear_priority_tip.text()
                assert "·" not in win.lbl_gear_priority_tip.text()

                custom_profile = {
                    "is_default": False,
                    "build_name": "번개 창 스파크 아크메이지",
                    "class_name": "Sorceress",
                    "ascendancy": "Stormweaver",
                    "weapon_type": "staff",
                    "skills": [
                        {
                            "skill": "불꽃 (Spark)",
                            "role": "메인",
                            "supports": ["관통 I", "번개 조율"],
                            "color": "#5FD3FF",
                        }
                    ],
                    "spirit_gems": [
                        {"rank": 1, "name": "대마법사 (Archmage)", "desc": "최대 마나 비례 번개 피해 추가", "color": "#5FD3FF"}
                    ],
                    "recommended_uniques": {"helmet": [[1, "금테", "모든 원소 저항 확보"]]},
                    "slot_core_stats": {"bow": "번개 주문 스킬 레벨 + 시전 속도"},
                }
                custom_layout = {
                    "origin_node_id": "50459",
                    "source": "https://mobalytics.gg/poe-2/builds/spark-stormweaver",
                    "nodes": [
                        {"id": "50459", "stage_id": "stage1_act1_2_lightning"},
                        {"id": "56651", "stage_id": "stage1_act1_2_lightning"},
                        {"id": "6772", "stage_id": "stage1_act1_2_lightning"},
                    ],
                }
                win._apply_build_profile_to_views(custom_profile, layout_data=custom_layout)
                app.processEvents()

                assert "번개 창 스파크 아크메이지" in win.in_app_skill_view.lbl_skills_banner.text()
                custom_skill_rows = "\n".join(_collect_widget_text(r) for r in win.in_app_skill_view.skill_rows)
                assert "불꽃 (Spark)" in custom_skill_rows
                assert "회오리 사격" not in custom_skill_rows
                assert not win.in_app_skill_view.is_bow_gem_recommended("회오리 사격")
                assert not win.in_app_skill_view._bow_panel.isVisible()
                assert win.in_app_passive_tree.canvas.target_ids == {"50459", "56651", "6772"}
                assert "번개 창 스파크 아크메이지" in win.in_app_equipment_view.lbl_header.text()
                custom_gear_txt = "\n".join(lbl.text() for lbl in win._gear_guide_row_labels)
                assert "시전 속도" in custom_gear_txt
                assert "80%" not in custom_gear_txt

                default_layout = json.loads((ROOT / "data" / "passive_tree_layout.json").read_text(encoding="utf-8-sig"))
                win._apply_build_profile_to_views(None, layout_data=default_layout)
                app.processEvents()
                assert win.in_app_passive_tree._imported_targets is None
                assert win.in_app_skill_view.is_bow_gem_recommended("회오리 사격")
                assert "회오리 사격" in "\n".join(_collect_widget_text(r) for r in win.in_app_skill_view.skill_rows)
            finally:
                win._quitting = True
                win.close()
                app.processEvents()
