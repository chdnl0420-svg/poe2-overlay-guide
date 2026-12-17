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
