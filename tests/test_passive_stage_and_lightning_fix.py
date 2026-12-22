"""TDD tests for v1.1.8:
1. Changing passive stage changes target_ids across stages (stage1 vs stage2 vs stage3 vs stage5).
2. Lv.14+ Ice Shot passive tree NEVER recommends lightning pen node '42065' (쇄도하는 전류),
   even after reload_from_layout().
"""
from __future__ import annotations

import json
import os

from PySide6 import QtWidgets

from in_app_game_views import InAppPassiveTreeWidget


def test_stage_combo_previews_and_syncs_at_actual_level_40():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from data_loader import GuideDataStore
    from overlay_ui import Poe2OverlayWindow

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    store = GuideDataStore()
    stages = store.get_passive_stages()
    tree = InAppPassiveTreeWidget(store=store)
    panel = SimpleNamespace(
        store=store, current_level=40, cmb_stage=QtWidgets.QComboBox(),
        in_app_passive_tree=tree, passive_layout=QtWidgets.QVBoxLayout(),
        passive_canvas=Mock(), user_state={"allocated_passive_ids": ["42065"]},
    )
    panel._refresh_passive_panel = lambda: Poe2OverlayWindow._refresh_passive_panel(panel)
    routes = {}
    for index, stage in enumerate(stages):
        panel.cmb_stage.addItem(stage["title"], stage["id"])
        panel.cmb_stage.setCurrentIndex(index)
        Poe2OverlayWindow._on_stage_combo_changed(panel, index)
        assert tree._level == 40
        assert "Lv.40" in tree.lbl_summary.text()
        assert "미리보기" in tree.lbl_summary.text()
        assert stage["title"] in tree.lbl_summary.text()
        assert tree.canvas.allocated_ids == {"42065"}
        assert tree.canvas.remove_ids == ({"42065"} if index else set())
        routes[stage["id"]] = frozenset(tree.canvas.target_ids)
        if index in (2, 3):
            previous = routes[stages[index - 1]["id"]]
            current = routes[stage["id"]]
            assert tree.canvas.forecast_ids == (previous & current) - {tree.canvas.origin_id, "42065"}
            assert tree.canvas.forecast_remove_ids == previous - current - {tree.canvas.origin_id}
            assert current - previous
            assert current - previous <= set(tree.unallocated_order)
            assert tree.canvas.forecast_ids.isdisjoint(tree.unallocated_order)
            if index == 2:
                stage3_count = len(tree.canvas.forecast_ids)
                assert stage3_count > 0
            else:
                assert len(tree.canvas.forecast_ids) > stage3_count
        assert any(tree.canvas.nodes_dict[n].get("stage_id") == stage["id"]
                   for n in tree.canvas.target_ids if n in tree.canvas.nodes_dict)
    assert len(set(routes.values())) == len(stages) == 6
    Poe2OverlayWindow._sync_stage_to_level(panel)
    current = store.match_passive_stage(40)["id"]
    assert panel.cmb_stage.currentData() == current
    assert "미리보기" not in tree.lbl_summary.text()
    assert not tree.canvas.forecast_ids and not tree.canvas.forecast_remove_ids
    assert tree.unallocated_order
    assert tree.canvas.target_ids == routes[current]
    assert tree.canvas.remove_ids == tree.canvas.allocated_ids == {"42065"}
    tree.set_build_state(level=40, preview_stage_id=stages[3]["id"])
    tree.reset_allocated()
    assert not tree.canvas.forecast_ids and not tree.canvas.forecast_remove_ids


def test_passive_tree_changes_across_stages_and_excludes_surging_currents():
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = InAppPassiveTreeWidget()

    # Stage 2 (Lv.14~40 Ice Shot): must NOT include '42065' (쇄도하는 전류)
    w.set_build_state(level=31)
    t_stage2 = set(w.canvas.target_ids)
    assert "42065" not in t_stage2, "Lv.31 Ice Shot must exclude '쇄도하는 전류' (42065)"

    # Stage 3 (Lv.41~65): must expand beyond Stage 2
    w.set_build_state(level=45)
    t_stage3 = set(w.canvas.target_ids)
    assert t_stage3 != t_stage2, "Switching stage to Lv.41~65 must update passive tree nodes"
    assert "42065" not in t_stage3

    # Stage 5 (Lv.80~90 Endgame): must differ from Stage 3
    w.set_build_state(level=82)
    t_stage5 = set(w.canvas.target_ids)
    assert t_stage5 != t_stage3, "Switching stage to Lv.80~90 must update passive tree nodes"
    assert "42065" not in t_stage5

    # Reload from passive_tree_layout.json at Lv.31 must STILL exclude '42065'
    layout_path = os.path.join(os.path.dirname(__file__), "..", "data", "passive_tree_layout.json")
    layout_data = json.loads(open(layout_path, encoding="utf-8").read())
    w.reload_from_layout(layout_data, level=31)
    assert "42065" not in w.canvas.target_ids, "reload_from_layout at Lv.31 must still exclude '쇄도하는 전류'"
